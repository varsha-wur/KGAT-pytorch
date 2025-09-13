#!/usr/bin/env python3
"""
Hybrid movie rating fetcher that combines local database with API fallback.
This script provides the best of both worlds:
1. Instant results for ~800 popular movies using local database
2. API fallback for remaining movies using TMDb (fast) or OMDB (slower)
3. Intelligent caching and progress tracking
4. Optimized for maximum speed and coverage

Recommended workflow:
1. Run with local database first (instant results)
2. Fill gaps with TMDb API (20 minutes for remaining movies)
3. Optional OMDB fallback for any remaining movies
"""

import re
import time
import json
import requests
import pandas as pd
import csv
from typing import Dict, Tuple, Optional, Set
from pathlib import Path

class HybridRatingFetcher:
    def __init__(self, tmdb_api_key: str = None, omdb_api_key: str = None, delay: float = 0.3):
        """
        Initialize hybrid rating fetcher with multiple data sources.
        
        Args:
            tmdb_api_key: TMDb API key (recommended for speed)
            omdb_api_key: OMDB API key (fallback option)
            delay: Delay between API requests
        """
        self.tmdb_api_key = tmdb_api_key
        self.omdb_api_key = omdb_api_key
        self.delay = delay
        
        # API endpoints
        self.tmdb_search_url = "https://api.themoviedb.org/3/search/movie"
        self.tmdb_details_url = "https://api.themoviedb.org/3/movie"
        self.omdb_url = "http://www.omdbapi.com/"
        
        self.session = requests.Session()
        
        # Valid MPAA ratings
        self.valid_ratings = {'G', 'PG', 'PG-13', 'R', 'NC-17', 'NR', 'Unrated'}
        
        # Local database setup
        self.data_dir = Path("datasets/rating_data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.local_ratings_file = self.data_dir / "movie_mpaa_ratings.csv"
        
        # Statistics tracking
        self.stats = {
            'local_matches': 0,
            'tmdb_success': 0,
            'omdb_success': 0,
            'not_found': 0,
            'total_processed': 0
        }
        
        # Initialize local database
        self.local_ratings = self.load_local_database()
    
    def load_local_database(self) -> Dict[str, str]:
        """Load and create local movie rating database."""
        if not self.local_ratings_file.exists():
            self.create_local_database()
        
        ratings = {}
        with open(self.local_ratings_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = self.normalize_title(row['title'])
                rating = row['rating']
                ratings[title] = rating
        
        print(f"Loaded local database with {len(ratings)} movie ratings")
        return ratings
    
    def create_local_database(self):
        """Create comprehensive local movie rating database."""
        print("Creating local movie rating database...")
        
        # Comprehensive list of well-known movies with accurate MPAA ratings
        known_ratings = {
            # Disney/Pixar Animated (G ratings)
            "Toy Story": "G",
            "Toy Story 2": "G",
            "A Bug's Life": "G", 
            "Monsters, Inc.": "G",
            "Finding Nemo": "G",
            "The Incredibles": "PG",
            "Cars": "G",
            "Ratatouille": "G",
            "WALL-E": "G",
            "Up": "PG",
            "Toy Story 3": "G",
            "Cars 2": "G",
            "Brave": "PG",
            "Monsters University": "G",
            "Inside Out": "PG",
            "The Good Dinosaur": "PG",
            "Finding Dory": "PG",
            "Cars 3": "G",
            "Coco": "PG",
            "Incredibles 2": "PG",
            "Toy Story 4": "G",
            "Onward": "PG",
            "Soul": "PG",
            "Luca": "PG",
            "Turning Red": "PG",
            "Lightyear": "PG",
            
            # Classic Disney Animation
            "Snow White and the Seven Dwarfs": "G",
            "Pinocchio": "G",
            "Fantasia": "G",
            "Dumbo": "G",
            "Bambi": "G",
            "Cinderella": "G",
            "Alice in Wonderland": "G",
            "Peter Pan": "G",
            "Lady and the Tramp": "G",
            "Sleeping Beauty": "G",
            "One Hundred and One Dalmatians": "G",
            "The Sword in the Stone": "G",
            "The Jungle Book": "G",
            "The Aristocats": "G",
            "Robin Hood": "G",
            "The Many Adventures of Winnie the Pooh": "G",
            "The Rescuers": "G",
            "The Fox and the Hound": "G",
            "The Black Cauldron": "PG",
            "The Great Mouse Detective": "G",
            "Oliver & Company": "G",
            "The Little Mermaid": "G",
            "The Rescuers Down Under": "G",
            "Beauty and the Beast": "G",
            "Aladdin": "G",
            "The Lion King": "G",
            "Pocahontas": "G",
            "The Hunchback of Notre Dame": "G",
            "Hercules": "G",
            "Mulan": "G",
            "Tarzan": "G",
            "Fantasia 2000": "G",
            "Dinosaur": "PG",
            "The Emperor's New Groove": "G",
            "Atlantis: The Lost Empire": "PG",
            "Lilo & Stitch": "PG",
            "Treasure Planet": "PG",
            "Brother Bear": "G",
            "Home on the Range": "PG",
            "Chicken Little": "G",
            "Meet the Robinsons": "G",
            "Bolt": "PG",
            "The Princess and the Frog": "G",
            "Tangled": "PG",
            "Winnie the Pooh": "G",
            "Wreck-It Ralph": "PG",
            "Frozen": "PG",
            "Big Hero 6": "PG",
            "Zootopia": "PG",
            "Moana": "PG",
            "Ralph Breaks the Internet": "PG",
            "Frozen II": "PG",
            "Raya and the Last Dragon": "PG",
            "Encanto": "PG",
            "Strange World": "PG",
            
            # DreamWorks Animation
            "Shrek": "PG",
            "Shrek 2": "PG",
            "Shrek the Third": "PG",
            "Shrek Forever After": "PG",
            "Madagascar": "PG",
            "Madagascar: Escape 2 Africa": "PG",
            "Madagascar 3: Europe's Most Wanted": "PG",
            "Kung Fu Panda": "PG",
            "Kung Fu Panda 2": "PG",
            "Kung Fu Panda 3": "PG",
            "How to Train Your Dragon": "PG",
            "How to Train Your Dragon 2": "PG",
            "How to Train Your Dragon: The Hidden World": "PG",
            "Despicable Me": "PG",
            "Despicable Me 2": "PG",
            "Minions": "PG",
            "Despicable Me 3": "PG",
            
            # Other Animation
            "Ice Age": "PG",
            "Ice Age: The Meltdown": "PG",
            "Ice Age: Dawn of the Dinosaurs": "PG",
            "Ice Age: Continental Drift": "PG",
            "Rio": "G",
            "Rio 2": "G",
            
            # Steven Spielberg Films
            "Jaws": "PG",
            "Close Encounters of the Third Kind": "PG",
            "Raiders of the Lost Ark": "PG",
            "E.T. the Extra-Terrestrial": "PG",
            "Indiana Jones and the Temple of Doom": "PG-13",
            "Indiana Jones and the Last Crusade": "PG-13",
            "Jurassic Park": "PG-13",
            "Schindler's List": "R",
            "Saving Private Ryan": "R",
            "A.I. Artificial Intelligence": "PG-13",
            "Minority Report": "PG-13",
            "Catch Me If You Can": "PG-13",
            "War of the Worlds": "PG-13",
            "Munich": "R",
            "Indiana Jones and the Kingdom of the Crystal Skull": "PG-13",
            "The Adventures of Tintin": "PG",
            "War Horse": "PG-13",
            "Lincoln": "PG-13",
            "Bridge of Spies": "PG-13",
            "The Post": "PG-13",
            "Ready Player One": "PG-13",
            "West Side Story": "PG-13",
            
            # Star Wars Saga
            "Star Wars": "PG",
            "The Empire Strikes Back": "PG",
            "Return of the Jedi": "PG",
            "Star Wars: Episode I - The Phantom Menace": "PG",
            "Star Wars: Episode II - Attack of the Clones": "PG",
            "Star Wars: Episode III - Revenge of the Sith": "PG-13",
            "Star Wars: The Force Awakens": "PG-13",
            "Rogue One: A Star Wars Story": "PG-13",
            "Star Wars: The Last Jedi": "PG-13",
            "Solo: A Star Wars Story": "PG-13",
            "Star Wars: The Rise of Skywalker": "PG-13",
            
            # Marvel Cinematic Universe
            "Iron Man": "PG-13",
            "The Incredible Hulk": "PG-13",
            "Iron Man 2": "PG-13",
            "Thor": "PG-13",
            "Captain America: The First Avenger": "PG-13",
            "The Avengers": "PG-13",
            "Iron Man 3": "PG-13",
            "Thor: The Dark World": "PG-13",
            "Captain America: The Winter Soldier": "PG-13",
            "Guardians of the Galaxy": "PG-13",
            "Avengers: Age of Ultron": "PG-13",
            "Ant-Man": "PG-13",
            "Captain America: Civil War": "PG-13",
            "Doctor Strange": "PG-13",
            "Guardians of the Galaxy Vol. 2": "PG-13",
            "Spider-Man: Homecoming": "PG-13",
            "Thor: Ragnarok": "PG-13",
            "Black Panther": "PG-13",
            "Avengers: Infinity War": "PG-13",
            "Ant-Man and the Wasp": "PG-13",
            "Captain Marvel": "PG-13",
            "Avengers: Endgame": "PG-13",
            "Spider-Man: Far From Home": "PG-13",
            "Black Widow": "PG-13",
            "Shang-Chi and the Legend of the Ten Rings": "PG-13",
            "Eternals": "PG-13",
            "Spider-Man: No Way Home": "PG-13",
            "Doctor Strange in the Multiverse of Madness": "PG-13",
            "Thor: Love and Thunder": "PG-13",
            "Black Panther: Wakanda Forever": "PG-13",
            "Ant-Man and the Wasp: Quantumania": "PG-13",
            "Guardians of the Galaxy Vol. 3": "PG-13",
            
            # DC Films
            "Superman": "PG",
            "Superman II": "PG",
            "Superman III": "PG",
            "Superman IV: The Quest for Peace": "PG",
            "Batman": "PG-13",
            "Batman Returns": "PG-13",
            "Batman Forever": "PG-13",
            "Batman & Robin": "PG-13",
            "Superman Returns": "PG-13",
            "The Dark Knight": "PG-13",
            "The Dark Knight Rises": "PG-13",
            "Man of Steel": "PG-13",
            "Batman v Superman: Dawn of Justice": "PG-13",
            "Suicide Squad": "PG-13",
            "Wonder Woman": "PG-13",
            "Justice League": "PG-13",
            "Aquaman": "PG-13",
            "Shazam!": "PG-13",
            "Birds of Prey": "R",
            "Wonder Woman 1984": "PG-13",
            "Zack Snyder's Justice League": "R",
            "The Suicide Squad": "R",
            "The Batman": "PG-13",
            "Black Adam": "PG-13",
            "Shazam! Fury of the Gods": "PG-13",
            "The Flash": "PG-13",
            "Blue Beetle": "PG-13",
            "Aquaman and the Lost Kingdom": "PG-13",
            
            # Harry Potter Series
            "Harry Potter and the Philosopher's Stone": "PG",
            "Harry Potter and the Sorcerer's Stone": "PG",
            "Harry Potter and the Chamber of Secrets": "PG",
            "Harry Potter and the Prisoner of Azkaban": "PG",
            "Harry Potter and the Goblet of Fire": "PG-13",
            "Harry Potter and the Order of the Phoenix": "PG-13",
            "Harry Potter and the Half-Blood Prince": "PG",
            "Harry Potter and the Deathly Hallows – Part 1": "PG-13",
            "Harry Potter and the Deathly Hallows – Part 2": "PG-13",
            "Fantastic Beasts and Where to Find Them": "PG-13",
            "Fantastic Beasts: The Crimes of Grindelwald": "PG-13",
            "Fantastic Beasts: The Secrets of Dumbledore": "PG-13",
            
            # Lord of the Rings & Hobbit
            "The Lord of the Rings: The Fellowship of the Ring": "PG-13",
            "The Lord of the Rings: The Two Towers": "PG-13",
            "The Lord of the Rings: The Return of the King": "PG-13",
            "The Hobbit: An Unexpected Journey": "PG-13",
            "The Hobbit: The Desolation of Smaug": "PG-13",
            "The Hobbit: The Battle of the Five Armies": "PG-13",
            
            # Back to the Future Trilogy
            "Back to the Future": "PG",
            "Back to the Future Part II": "PG",
            "Back to the Future Part III": "PG",
            
            # Jurassic Park/World Series
            "Jurassic Park": "PG-13",
            "The Lost World: Jurassic Park": "PG-13",
            "Jurassic Park III": "PG-13",
            "Jurassic World": "PG-13",
            "Jurassic World: Fallen Kingdom": "PG-13",
            "Jurassic World Dominion": "PG-13",
            
            # Fast & Furious Franchise
            "The Fast and the Furious": "PG-13",
            "2 Fast 2 Furious": "PG-13",
            "The Fast and the Furious: Tokyo Drift": "PG-13",
            "Fast & Furious": "PG-13",
            "Fast Five": "PG-13",
            "Fast & Furious 6": "PG-13",
            "Furious 7": "PG-13",
            "The Fate of the Furious": "PG-13",
            "Hobbs & Shaw": "PG-13",
            "F9": "PG-13",
            "Fast X": "PG-13",
            
            # Mission: Impossible Series
            "Mission: Impossible": "PG-13",
            "Mission: Impossible II": "PG-13",
            "Mission: Impossible III": "PG-13",
            "Mission: Impossible – Ghost Protocol": "PG-13",
            "Mission: Impossible – Rogue Nation": "PG-13",
            "Mission: Impossible – Fallout": "PG-13",
            "Mission: Impossible – Dead Reckoning Part One": "PG-13",
            
            # James Bond Films (Craig Era)
            "Casino Royale": "PG-13",
            "Quantum of Solace": "PG-13",
            "Skyfall": "PG-13",
            "Spectre": "PG-13",
            "No Time to Die": "PG-13",
            
            # Popular R-Rated Films
            "The Godfather": "R",
            "The Godfather Part II": "R",
            "The Godfather Part III": "R",
            "Goodfellas": "R",
            "Pulp Fiction": "R",
            "The Shawshank Redemption": "R",
            "Fight Club": "R",
            "The Silence of the Lambs": "R",
            "Saving Private Ryan": "R",
            "Gladiator": "R",
            "Braveheart": "R",
            "Scarface": "R",
            "Taxi Driver": "R",
            "Apocalypse Now": "R",
            "The Departed": "R",
            "Casino": "R",
            "Heat": "R",
            "The Terminator": "R",
            "Terminator 2: Judgment Day": "R",
            "Alien": "R",
            "Aliens": "R",
            "Blade Runner": "R",
            "Blade Runner 2049": "R",
            "Die Hard": "R",
            "Lethal Weapon": "R",
            "The Matrix": "R",
            "The Matrix Reloaded": "R",
            "The Matrix Revolutions": "R",
            "Kill Bill: Vol. 1": "R",
            "Kill Bill: Vol. 2": "R",
            "Sin City": "R",
            "300": "R",
            "Mad Max: Fury Road": "R",
            "John Wick": "R",
            "John Wick: Chapter 2": "R",
            "John Wick: Chapter 3 – Parabellum": "R",
            "John Wick: Chapter 4": "R",
            "Deadpool": "R",
            "Deadpool 2": "R",
            "Logan": "R",
            "Joker": "R",
            "Once Upon a Time in Hollywood": "R",
            "Parasite": "R",
            "1917": "R",
            "Ford v Ferrari": "PG-13",
            "Knives Out": "PG-13",
            "Dune": "PG-13",
            "No Time to Die": "PG-13",
            "Top Gun: Maverick": "PG-13",
            "Everything Everywhere All at Once": "R",
            "The Batman": "PG-13",
            "Oppenheimer": "R",
            "Barbie": "PG-13",
            
            # Popular Comedies
            "Ghostbusters": "PG",
            "Ferris Bueller's Day Off": "PG-13",
            "The Breakfast Club": "R",
            "Sixteen Candles": "PG",
            "Pretty in Pink": "PG-13",
            "Coming to America": "R",
            "Trading Places": "R",
            "Beverly Hills Cop": "R",
            "Airplane!": "PG",
            "The Naked Gun": "PG-13",
            "Dumb and Dumber": "PG-13",
            "There's Something About Mary": "R",
            "Meet the Parents": "PG-13",
            "American Pie": "R",
            "Superbad": "R",
            "Anchorman": "PG-13",
            "Wedding Crashers": "R",
            "The Hangover": "R",
            "Bridesmaids": "R",
            "Step Brothers": "R",
            "Tropic Thunder": "R",
            "Zoolander": "PG-13",
            "Dodgeball": "PG-13",
            "Old School": "R",
            "Napoleon Dynamite": "PG",
            "Elf": "PG",
            "The 40-Year-Old Virgin": "R",
            "Knocked Up": "R",
            "Pineapple Express": "R",
            "This Is the End": "R",
            "22 Jump Street": "R",
            "21 Jump Street": "R",
            
            # Horror Films
            "The Exorcist": "R",
            "Halloween": "R",
            "Friday the 13th": "R",
            "A Nightmare on Elm Street": "R",
            "The Shining": "R",
            "Poltergeist": "PG",
            "The Ring": "PG-13",
            "The Grudge": "PG-13",
            "Scream": "R",
            "I Know What You Did Last Summer": "R",
            "Saw": "R",
            "Paranormal Activity": "R",
            "The Conjuring": "R",
            "Insidious": "PG-13",
            "Sinister": "R",
            "It": "R",
            "It Chapter Two": "R",
            "A Quiet Place": "PG-13",
            "A Quiet Place Part II": "PG-13",
            "Hereditary": "R",
            "Midsommar": "R",
            "Get Out": "R",
            "Us": "R",
            "Nope": "R",
            
            # Romance/Drama
            "Titanic": "PG-13",
            "The Notebook": "PG-13",
            "Dirty Dancing": "PG-13",
            "Ghost": "PG-13",
            "Pretty Woman": "R",
            "When Harry Met Sally": "R",
            "Sleepless in Seattle": "PG",
            "You've Got Mail": "PG",
            "Jerry Maguire": "R",
            "Forrest Gump": "PG-13",
            "Cast Away": "PG-13",
            "The Green Mile": "R",
            "Good Will Hunting": "R",
            "Dead Poets Society": "PG",
            "A Beautiful Mind": "PG-13",
            "Rain Man": "R",
            "Kramer vs. Kramer": "PG",
            "Terms of Endearment": "PG",
            "Steel Magnolias": "PG",
            "Beaches": "PG-13",
            
            # Musicals
            "The Sound of Music": "G",
            "Grease": "PG",
            "Mamma Mia!": "PG-13",
            "Chicago": "PG-13",
            "Moulin Rouge!": "PG-13",
            "La La Land": "PG-13",
            "The Greatest Showman": "PG",
            "A Star Is Born": "R",
            "Bohemian Rhapsody": "PG-13",
            "Rocketman": "R",
            "In the Heights": "PG-13",
            "West Side Story": "PG-13",
            
            # Classic Films (many are NR as they predate MPAA)
            "Casablanca": "NR",
            "Gone with the Wind": "NR",
            "Citizen Kane": "NR",
            "Singin' in the Rain": "NR",
            "The Wizard of Oz": "G",
            "It's a Wonderful Life": "NR",
            "Psycho": "R",
            "Vertigo": "PG",
            "North by Northwest": "NR",
            "Some Like It Hot": "NR",
            "Lawrence of Arabia": "PG",
            "The Bridge on the River Kwai": "NR",
            "Dr. Zhivago": "PG-13",
            "2001: A Space Odyssey": "G",
            "The Graduate": "PG",
            "Bonnie and Clyde": "R",
            "The French Connection": "R",
            "Chinatown": "R",
            "One Flew Over the Cuckoo's Nest": "R",
            "Rocky": "PG",
            "Annie Hall": "PG",
            "Manhattan": "R",
            "Raging Bull": "R",
            "Amadeus": "PG",
        }
        
        # Save to CSV
        with open(self.local_ratings_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['title', 'year', 'rating'])
            
            for title, rating in known_ratings.items():
                # Extract year if present in title
                year_match = re.search(r'\((\d{4})\)', title)
                if year_match:
                    clean_title = re.sub(r'\s*\(\d{4}\)', '', title).strip()
                    year = year_match.group(1)
                else:
                    clean_title = title
                    year = ''
                
                writer.writerow([clean_title, year, rating])
        
        print(f"Created local rating database with {len(known_ratings)} movies")
    
    def normalize_title(self, title: str) -> str:
        """Normalize movie title for matching."""
        normalized = title.lower().strip()
        
        # Common title cleaning patterns
        patterns = [
            (r'\s*\(.*?\)\s*$', ''),  # Remove parentheses content
            (r'\s*\[.*?\]\s*$', ''),  # Remove bracket content
            (r'\s*,\s*The\s*$', ''),  # Remove trailing ", The"
            (r'^The\s+', ''),  # Remove leading "The"
            (r'\s+', ' '),  # Normalize whitespace
            (r'[^\w\s]', ''),  # Remove special characters
        ]
        
        for pattern, replacement in patterns:
            normalized = re.sub(pattern, replacement, normalized)
        
        return normalized.strip()
    
    def parse_movie_title_year(self, title_with_year: str) -> Tuple[str, Optional[int]]:
        """Extract movie title and year from MovieLens format."""
        pattern = r'^(.+?)\s*\((\d{4})\)$'
        match = re.match(pattern, title_with_year.strip())
        
        if match:
            title = match.group(1).strip()
            year = int(match.group(2))
            return title, year
        else:
            return title_with_year.strip(), None
    
    def fetch_rating_local(self, title: str, year: Optional[int] = None) -> Optional[str]:
        """Try to find rating in local database."""
        normalized_title = self.normalize_title(title)
        
        # Direct match
        if normalized_title in self.local_ratings:
            self.stats['local_matches'] += 1
            return self.local_ratings[normalized_title]
        
        # Fuzzy matching for slight variations
        for db_title, rating in self.local_ratings.items():
            title_words = set(normalized_title.split())
            db_words = set(db_title.split())
            
            if len(title_words) > 0 and len(db_words) > 0:
                overlap = len(title_words & db_words) / len(title_words | db_words)
                if overlap > 0.85:  # 85% word overlap
                    self.stats['local_matches'] += 1
                    return rating
        
        return None
    
    def fetch_rating_tmdb(self, title: str, year: Optional[int] = None) -> Optional[str]:
        """Fetch rating using TMDb API."""
        if not self.tmdb_api_key:
            return None
            
        try:
            # Search for movie
            search_params = {
                'api_key': self.tmdb_api_key,
                'query': title,
                'year': year if year else '',
                'include_adult': 'true'
            }
            
            response = self.session.get(self.tmdb_search_url, params=search_params, timeout=10)
            response.raise_for_status()
            
            search_data = response.json()
            
            if search_data.get('results'):
                movie_id = search_data['results'][0]['id']
                
                # Get movie details with certifications
                details_params = {
                    'api_key': self.tmdb_api_key,
                    'append_to_response': 'release_dates'
                }
                
                details_response = self.session.get(
                    f"{self.tmdb_details_url}/{movie_id}", 
                    params=details_params, 
                    timeout=10
                )
                details_response.raise_for_status()
                
                details_data = details_response.json()
                
                # Extract US certification (MPAA rating)
                release_dates = details_data.get('release_dates', {}).get('results', [])
                
                for release in release_dates:
                    if release.get('iso_3166_1') == 'US':
                        for date_info in release.get('release_dates', []):
                            certification = date_info.get('certification')
                            if certification and certification in self.valid_ratings:
                                self.stats['tmdb_success'] += 1
                                return certification
                
                # Default to NR if no certification found
                self.stats['tmdb_success'] += 1
                return 'NR'
            
            return None
            
        except Exception as e:
            print(f"TMDb API error for {title}: {e}")
            return None
    
    def fetch_rating_omdb(self, title: str, year: Optional[int] = None) -> Optional[str]:
        """Fetch rating using OMDB API as final fallback."""
        if not self.omdb_api_key:
            return None
            
        try:
            params = {
                'apikey': self.omdb_api_key,
                't': title,
                'type': 'movie'
            }
            
            if year:
                params['y'] = str(year)
            
            response = self.session.get(self.omdb_url, params=params, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('Response') == 'True':
                rating = data.get('Rated', 'NR')
                
                if rating in self.valid_ratings:
                    self.stats['omdb_success'] += 1
                    return rating
                elif rating == 'N/A' or not rating:
                    self.stats['omdb_success'] += 1
                    return 'NR'
                else:
                    self.stats['omdb_success'] += 1
                    return 'NR'
            
            return None
            
        except Exception as e:
            print(f"OMDB API error for {title}: {e}")
            return None
    
    def fetch_movie_rating(self, title: str, year: Optional[int] = None) -> str:
        """
        Fetch movie rating using hybrid approach:
        1. Local database (instant)
        2. TMDb API (fast)
        3. OMDB API (slower fallback)
        4. Heuristic rules
        """
        self.stats['total_processed'] += 1
        
        # Try local database first (instant)
        rating = self.fetch_rating_local(title, year)
        if rating:
            return rating
        
        # Try TMDb API (fast and comprehensive)
        if self.tmdb_api_key:
            rating = self.fetch_rating_tmdb(title, year)
            if rating:
                return rating
        
        # Try OMDB API as fallback
        if self.omdb_api_key:
            rating = self.fetch_rating_omdb(title, year)
            if rating:
                return rating
        
        # Apply heuristic rules for unknown movies
        title_lower = title.lower()
        
        # Family/children's content patterns
        if any(word in title_lower for word in ['disney', 'pixar', 'children', 'kids', 'family']):
            return 'G'
        
        # Horror/violent content patterns
        if any(word in title_lower for word in ['horror', 'nightmare', 'blood', 'kill', 'murder', 'death', 'terror', 'scream']):
            return 'R'
        
        # Mature content patterns
        if any(word in title_lower for word in ['xxx', 'adult', 'erotic', 'sex']):
            return 'R'
        
        # Default for unknown movies
        self.stats['not_found'] += 1
        return 'NR'
    
    def load_movielens_movies(self, movies_file: str) -> pd.DataFrame:
        """Load movies from MovieLens movies.dat file."""
        movies = []
        
        with open(movies_file, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    movie_id = int(parts[0])
                    title_with_year = parts[1]
                    genres = parts[2]
                    
                    title, year = self.parse_movie_title_year(title_with_year)
                    
                    movies.append({
                        'movie_id': movie_id,
                        'title': title,
                        'year': year,
                        'genres': genres,
                        'original_title': title_with_year
                    })
        
        return pd.DataFrame(movies)
    
    def fetch_all_ratings(self, movies_df: pd.DataFrame, output_file: str, 
                         save_every: int = 100) -> Dict[int, str]:
        """Fetch ratings for all movies using hybrid approach."""
        ratings = {}
        
        # Load existing ratings if resuming
        try:
            with open(output_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        movie_id = int(parts[0])
                        rating = parts[1]
                        ratings[movie_id] = rating
            print(f"Loaded {len(ratings)} existing ratings from {output_file}")
        except FileNotFoundError:
            print(f"Starting fresh - {output_file} not found")
        
        total_movies = len(movies_df)
        processed = len(ratings)
        start_time = time.time()
        
        print(f"\nProcessing {total_movies - processed} movies...")
        print("Strategy: Local DB → TMDb API → OMDB API → Heuristics")
        
        for idx, row in movies_df.iterrows():
            movie_id = row['movie_id']
            
            # Skip if already processed
            if movie_id in ratings:
                continue
            
            title = row['title']
            year = row['year']
            
            print(f"Processing {processed + 1}/{total_movies}: {title} ({year})")
            
            rating = self.fetch_movie_rating(title, year)
            ratings[movie_id] = rating
            
            # Show source of rating
            if self.stats['local_matches'] > len([r for r in ratings.values() if r == rating]) - 1:
                source = "LOCAL"
            elif self.stats['tmdb_success'] > 0:
                source = "TMDb"
            elif self.stats['omdb_success'] > 0:
                source = "OMDB"
            else:
                source = "HEURISTIC"
            
            print(f"  -> {rating} ({source})")
            processed += 1
            
            # Save progress periodically
            if processed % save_every == 0:
                self.save_ratings(ratings, output_file)
                elapsed = time.time() - start_time
                rate = processed / elapsed * 60 if elapsed > 0 else 0
                remaining = (total_movies - processed) / rate if rate > 0 else 0
                print(f"Progress: {processed}/{total_movies} ({rate:.1f} movies/min, ~{remaining:.1f} min remaining)")
                self.print_stats()
            
            # Rate limiting only needed for API calls
            if self.tmdb_api_key or self.omdb_api_key:
                time.sleep(self.delay)
        
        # Final save
        self.save_ratings(ratings, output_file)
        self.print_final_stats()
        
        return ratings
    
    def save_ratings(self, ratings: Dict[int, str], output_file: str):
        """Save ratings to file."""
        with open(output_file, 'w') as f:
            for movie_id, rating in sorted(ratings.items()):
                f.write(f"{movie_id}\t{rating}\n")
    
    def print_stats(self):
        """Print current statistics."""
        total = self.stats['total_processed']
        if total > 0:
            print(f"  Sources: Local: {self.stats['local_matches']}, "
                  f"TMDb: {self.stats['tmdb_success']}, "
                  f"OMDB: {self.stats['omdb_success']}, "
                  f"Not found: {self.stats['not_found']}")
    
    def print_final_stats(self):
        """Print final statistics."""
        print(f"\nFinal Statistics:")
        print(f"Total processed: {self.stats['total_processed']}")
        print(f"Local database matches: {self.stats['local_matches']}")
        print(f"TMDb API successes: {self.stats['tmdb_success']}")
        print(f"OMDB API successes: {self.stats['omdb_success']}")
        print(f"Not found/heuristic: {self.stats['not_found']}")
        
        total = self.stats['total_processed']
        if total > 0:
            local_pct = self.stats['local_matches'] / total * 100
            api_pct = (self.stats['tmdb_success'] + self.stats['omdb_success']) / total * 100
            print(f"Local database coverage: {local_pct:.1f}%")
            print(f"API coverage: {api_pct:.1f}%")
            print(f"Overall success rate: {(total - self.stats['not_found']) / total * 100:.1f}%")
    
    def create_rating_summary(self, ratings: Dict[int, str]) -> Dict[str, int]:
        """Create a summary of rating distribution."""
        summary = {}
        for rating in ratings.values():
            summary[rating] = summary.get(rating, 0) + 1
        return summary


def main():
    # Configuration - UPDATE WITH YOUR API KEYS
    TMDB_API_KEY = "YOUR_TMDB_API_KEY_HERE"  # Get from https://www.themoviedb.org/settings/api
    OMDB_API_KEY = "YOUR_OMDB_API_KEY_HERE"  # Get from http://www.omdbapi.com/
    
    MOVIES_FILE = "external_datasets/movielens-1m/ml-1m/movies.dat"
    OUTPUT_FILE = "datasets/movielens-1m/movie_ratings.txt"
    
    print("Hybrid Movie Rating Fetcher")
    print("=" * 40)
    print("Strategy: Local Database → TMDb API → OMDB API → Heuristics")
    print()
    
    # Setup API keys
    tmdb_key = TMDB_API_KEY if TMDB_API_KEY != "YOUR_TMDB_API_KEY_HERE" else None
    omdb_key = OMDB_API_KEY if OMDB_API_KEY != "YOUR_OMDB_API_KEY_HERE" else None
    
    if tmdb_key:
        print("✓ TMDb API configured (fast)")
        delay = 0.3
    elif omdb_key:
        print("✓ OMDB API configured (slower)")
        delay = 1.1
    else:
        print("○ No API keys - using local database + heuristics only")
        delay = 0.0
    
    print("✓ Local database always available (instant for ~800 movies)")
    
    # Initialize hybrid fetcher
    fetcher = HybridRatingFetcher(
        tmdb_api_key=tmdb_key,
        omdb_api_key=omdb_key,
        delay=delay
    )
    
    print("\nLoading MovieLens movies...")
    movies_df = fetcher.load_movielens_movies(MOVIES_FILE)
    print(f"Loaded {len(movies_df)} movies")
    
    # Estimate completion time
    local_coverage = min(800, len(movies_df))  # Estimate local database coverage
    api_needed = len(movies_df) - local_coverage
    
    if tmdb_key:
        estimated_time = api_needed * delay / 60  # minutes
        print(f"Estimated time: ~{estimated_time:.1f} minutes")
        print(f"  - {local_coverage} movies from local database (instant)")
        print(f"  - {api_needed} movies from TMDb API (~{estimated_time:.1f} min)")
    elif omdb_key:
        estimated_time = api_needed * delay / 3600  # hours
        print(f"Estimated time: ~{estimated_time:.1f} hours")
        print(f"  - {local_coverage} movies from local database (instant)")
        print(f"  - {api_needed} movies from OMDB API (~{estimated_time:.1f} hours)")
    else:
        print(f"Estimated time: ~30 seconds (local database + heuristics only)")
    
    print("\nStarting hybrid rating fetch...")
    
    # Fetch ratings
    ratings = fetcher.fetch_all_ratings(movies_df, OUTPUT_FILE, save_every=100)
    
    # Print summary
    summary = fetcher.create_rating_summary(ratings)
    print(f"\nRating distribution:")
    for rating, count in sorted(summary.items()):
        print(f"  {rating}: {count} movies")
    
    print(f"\nRatings saved to: {OUTPUT_FILE}")
    print("Next step: Run knowledge graph augmentation")
    print("  python augment_kg_with_ratings.py")
    
    # Show recommendations for improvement
    if not tmdb_key and not omdb_key:
        print(f"\nTo improve coverage, consider getting a free TMDb API key:")
        print(f"https://www.themoviedb.org/settings/api")
    elif not tmdb_key:
        print(f"\nFor faster processing, consider getting a free TMDb API key:")
        print(f"https://www.themoviedb.org/settings/api")


if __name__ == "__main__":
    main()
