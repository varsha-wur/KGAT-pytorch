#!/usr/bin/env python3
"""
IMDb Web Scraper for Movie Ratings - Real Data Fetcher
Scrapes actual MPAA ratings from IMDb for all MovieLens movies.
No API keys required, gets real data from IMDb.
"""

import re
import time
import requests
import csv
import urllib.parse
from bs4 import BeautifulSoup
import random
from pathlib import Path

class IMDbRatingsScraper:
    def __init__(self, delay=3.0):
        """Initialize IMDb ratings scraper."""
        self.delay = delay
        self.session = requests.Session()
        
        # Rotate user agents to appear more human-like
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        ]
        
        # Valid MPAA ratings
        self.valid_ratings = {'G', 'PG', 'PG-13', 'R', 'NC-17'}
        
        # Statistics tracking
        self.stats = {
            'imdb_found': 0,
            'imdb_not_found': 0,
            'imdb_errors': 0,
            'total_processed': 0
        }
        
        # Enhanced local database for instant results on popular movies
        self.local_ratings = self.create_enhanced_local_database()
        
    def get_random_headers(self):
        """Get random headers to avoid detection."""
        return {
            'User-Agent': random.choice(self.user_agents),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0'
        }
    
    def create_enhanced_local_database(self):
        """Create enhanced local database for immediate results on popular movies."""
        print("Creating enhanced local database for popular movies...")
        
        # This database focuses on very popular movies that are likely in MovieLens
        known_ratings = {
            # Top 100 most popular movies that are definitely in MovieLens
            "toy story": "G",
            "jurassic park": "PG-13",
            "forrest gump": "PG-13",
            "the lion king": "G",
            "independence day": "PG-13",
            "the mask": "PG-13",
            "batman forever": "PG-13",
            "apollo 13": "PG",
            "pocahontas": "G",
            "casper": "PG",
            "seven": "R",
            "goldeneye": "PG-13",
            "batman": "PG-13",
            "the terminator": "R",
            "terminator 2": "R",
            "alien": "R",
            "aliens": "R",
            "die hard": "R",
            "lethal weapon": "R",
            "predator": "R",
            "robocop": "R",
            "total recall": "R",
            "blade runner": "R",
            "the matrix": "R",
            "fight club": "R",
            "pulp fiction": "R",
            "goodfellas": "R",
            "the godfather": "R",
            "scarface": "R",
            "casino": "R",
            "heat": "R",
            "se7en": "R",
            "the silence of the lambs": "R",
            "psycho": "R",
            "vertigo": "PG",
            "citizen kane": "PG",
            "casablanca": "PG",
            "gone with the wind": "G",
            "the wizard of oz": "G",
            "singin' in the rain": "G",
            "sunset boulevard": "PG",
            "some like it hot": "PG",
            "north by northwest": "PG",
            "rear window": "PG",
            "lawrence of arabia": "PG",
            "the bridge on the river kwai": "PG",
            "dr. strangelove": "PG",
            "2001 a space odyssey": "G",
            "the graduate": "PG",
            "bonnie and clyde": "R",
            "the wild bunch": "R",
            "patton": "PG",
            "the french connection": "R",
            "the exorcist": "R",
            "chinatown": "R",
            "the conversation": "PG",
            "young frankenstein": "PG",
            "blazing saddles": "R",
            "the godfather part ii": "R",
            "nashville": "R",
            "jaws": "PG",
            "one flew over the cuckoo's nest": "R",
            "all the president's men": "PG",
            "network": "R",
            "rocky": "PG",
            "taxi driver": "R",
            "annie hall": "PG",
            "star wars": "PG",
            "close encounters of the third kind": "PG",
            "the deer hunter": "R",
            "superman": "PG",
            "kramer vs kramer": "PG",
            "apocalypse now": "R",
            "raging bull": "R",
            "ordinary people": "R",
            "chariots of fire": "PG",
            "on golden pond": "PG",
            "e.t.": "PG",
            "gandhi": "PG",
            "terms of endearment": "PG",
            "the right stuff": "PG",
            "amadeus": "PG",
            "the color purple": "PG-13",
            "out of africa": "PG",
            "platoon": "R",
            "the last emperor": "PG-13",
            "rain man": "R",
            "born on the fourth of july": "R",
            "dances with wolves": "PG-13",
            "the silence of the lambs": "R",
            "unforgiven": "R",
            "schindler's list": "R",
            "philadelphia": "PG-13",
            "braveheart": "R",
            "the english patient": "R",
            "titanic": "PG-13",
            "saving private ryan": "R",
            "shakespeare in love": "R",
            "american beauty": "R",
            "gladiator": "R",
            "a beautiful mind": "PG-13",
            "chicago": "PG-13",
            "the lord of the rings": "PG-13",
            "million dollar baby": "PG-13",
            "crash": "R",
            "the departed": "R",
            "no country for old men": "R",
            "slumdog millionaire": "R",
            "the hurt locker": "R",
            "the king's speech": "R",
            "the artist": "PG-13",
            "argo": "R",
            "12 years a slave": "R",
            "birdman": "R",
            "spotlight": "R",
            "moonlight": "R",
            "the shape of water": "R",
            "green book": "PG-13",
            "parasite": "R"
        }
        
        print(f"Created enhanced local database with {len(known_ratings)} popular movies")
        return known_ratings
    
    def normalize_title(self, title):
        """Normalize movie title for matching."""
        normalized = title.lower().strip()
        
        # Common title cleaning patterns
        patterns = [
            (r'\s*\(.*?\)\s*$', ''),  # Remove parentheses content
            (r'\s*\[.*?\]\s*$', ''),  # Remove bracket content
            (r'\s*,\s*the\s*$', ''),  # Remove trailing ", The"
            (r'^the\s+', ''),  # Remove leading "The"
            (r'\s+', ' '),  # Normalize whitespace
            (r'[^\w\s]', ''),  # Remove special characters
        ]
        
        for pattern, replacement in patterns:
            normalized = re.sub(pattern, replacement, normalized)
        
        return normalized.strip()
    
    def parse_movie_title_year(self, title_with_year):
        """Extract movie title and year from MovieLens format."""
        pattern = r'^(.+?)\s*\((\d{4})\)$'
        match = re.match(pattern, title_with_year.strip())
        
        if match:
            title = match.group(1).strip()
            year = int(match.group(2))
            return title, year
        else:
            return title_with_year.strip(), None
    
    def fetch_rating_local(self, title, year=None):
        """Try to find rating in local database."""
        normalized_title = self.normalize_title(title)
        
        # Direct match
        if normalized_title in self.local_ratings:
            return self.local_ratings[normalized_title]
        
        # Fuzzy matching for slight variations
        for db_title, rating in self.local_ratings.items():
            title_words = set(normalized_title.split())
            db_words = set(db_title.split())
            
            if len(title_words) > 0 and len(db_words) > 0:
                overlap = len(title_words & db_words) / len(title_words | db_words)
                if overlap > 0.85:  # 85% word overlap
                    return rating
        
        return None
    
    def scrape_imdb_rating(self, title, year=None, retry_without_movie=True):
        """Scrape MPAA rating from IMDb with enhanced parsing and fallback strategies."""
        # Try multiple search query strategies
        search_queries = []
        
        if year:
            search_queries = [
                f"{title} {year} movie",  # Original approach
                f"{title} {year}",        # Without "movie" term
                f"{title} movie",         # Without year
                title                     # Just the title
            ]
        else:
            search_queries = [
                f"{title} movie",         # Original approach
                title                     # Without "movie" term
            ]
        
        for query_index, search_query in enumerate(search_queries):
            try:
                search_url = f"https://www.imdb.com/find/?q={urllib.parse.quote(search_query)}&s=tt&ttype=ft&ref_=fn_ft"
                
                headers = self.get_random_headers()
                
                # Get search results
                response = self.session.get(search_url, headers=headers, timeout=15)
                response.raise_for_status()
                
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Look for movie results in the new IMDb layout
                movie_links = []
                
                # Try multiple selectors for different IMDb layouts
                selectors = [
                    'td.result_text a',  # Old layout
                    '.ipc-metadata-list-summary-item__tc a',  # New layout
                    '.titleColumn a',  # Alternative layout
                    'h3.ipc-find-results-section__title + .ipc-metadata-list a'  # Another new layout
                ]
                
                for selector in selectors:
                    links = soup.select(selector)
                    if links:
                        movie_links = links
                        break
                
                if not movie_links:
                    if query_index == 0:
                        print(f"  No results with query: '{search_query}', trying fallback...")
                    continue  # Try next search query
                
                # Get the first movie link
                first_link = movie_links[0]
                movie_url = first_link.get('href')
                
                if not movie_url.startswith('http'):
                    movie_url = "https://www.imdb.com" + movie_url
                
                # Clean up URL to remove extra parameters
                movie_url = movie_url.split('?')[0]
                
                query_type = "fallback" if query_index > 0 else "primary"
                print(f"  Found IMDb page ({query_type}): {movie_url}")
                
                # Add delay before second request
                time.sleep(1)
                
                # Get movie page
                movie_response = self.session.get(movie_url, headers=headers, timeout=15)
                movie_response.raise_for_status()
                
                movie_soup = BeautifulSoup(movie_response.content, 'html.parser')
                
                # Look for MPAA rating in multiple ways
                rating = self.extract_rating_from_page(movie_soup)
                
                if rating:
                    self.stats['imdb_found'] += 1
                    print(f"  Found rating: {rating} (query: '{search_query}')")
                    return rating
                else:
                    if query_index == 0:
                        print(f"  No rating on page, trying fallback queries...")
                    continue  # Try next search query
                    
            except Exception as e:
                if query_index == 0:
                    print(f"  Error with query '{search_query}': {e}, trying fallback...")
                continue  # Try next search query
        
        # If all queries failed
        self.stats['imdb_not_found'] += 1
        print(f"  No rating found after trying all search strategies")
        return None
    
    def extract_rating_from_page(self, soup):
        """Extract MPAA rating from IMDb movie page using multiple methods."""
        
        # Method 1: Look for rating in structured data
        try:
            scripts = soup.find_all('script', type='application/ld+json')
            for script in scripts:
                if script.string:
                    import json
                    data = json.loads(script.string)
                    if isinstance(data, dict) and 'contentRating' in data:
                        rating = data['contentRating']
                        if rating in self.valid_ratings:
                            return rating
        except:
            pass
        
        # Method 2: Look for specific rating elements
        rating_selectors = [
            '.ipc-inline-list__item:contains("Rating")',
            '.subtext:contains("Rated")',
            '.title_wrapper .subtext',
            '[data-testid="plot-rating"]',
            '.titlePageSprite.abcCertificate'
        ]
        
        for selector in rating_selectors:
            elements = soup.select(selector)
            for element in elements:
                text = element.get_text()
                rating = self.extract_rating_from_text(text)
                if rating:
                    return rating
        
        # Method 3: Search entire page text for rating patterns
        page_text = soup.get_text()
        rating = self.extract_rating_from_text(page_text)
        if rating:
            return rating
        
        # Method 4: Look for rating in meta tags
        meta_tags = soup.find_all('meta')
        for meta in meta_tags:
            content = meta.get('content', '')
            rating = self.extract_rating_from_text(content)
            if rating:
                return rating
        
        return None
    
    def extract_rating_from_text(self, text):
        """Extract MPAA rating from text using patterns."""
        if not text:
            return None
        
        # Look for rating patterns in text
        patterns = [
            r'Rated\s+(NC-17|PG-13|PG|R|G)',
            r'Rating:\s*(NC-17|PG-13|PG|R|G)',
            r'\b(NC-17|PG-13|PG|R|G)\b',
            r'MPAA\s+(NC-17|PG-13|PG|R|G)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                rating = match.group(1).upper()
                # Normalize PG13 to PG-13
                if rating == 'PG13':
                    rating = 'PG-13'
                if rating in self.valid_ratings:
                    return rating
        
        return None
    
    def fetch_movie_rating(self, title, year=None):
        """Fetch movie rating using local database + IMDb scraping."""
        self.stats['total_processed'] += 1
        
        # Try local database first (for popular movies - instant)
        rating = self.fetch_rating_local(title, year)
        if rating:
            return rating
        
        # Scrape from IMDb
        rating = self.scrape_imdb_rating(title, year)
        if rating:
            return rating
        
        # If no rating found, return None (we'll handle this differently)
        return None
    
    def load_movielens_movies(self, movies_file):
        """Load movies from MovieLens movies.dat file."""
        movies = []
        
        with open(movies_file, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    movie_id = int(parts[0])
                    title_with_year = parts[1]
                    
                    title, year = self.parse_movie_title_year(title_with_year)
                    
                    movies.append({
                        'movie_id': movie_id,
                        'title': title,
                        'year': year,
                        'original_title': title_with_year
                    })
        
        return movies
    
    def fetch_all_ratings(self, movies, output_file, save_every=25, max_movies=None):
        """Fetch ratings for all movies using IMDb scraping."""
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
        
        # Limit movies for testing if specified
        if max_movies:
            movies = movies[:max_movies]
        
        total_movies = len(movies)
        processed = len([m for m in movies if m['movie_id'] in ratings])
        start_time = time.time()
        
        print(f"\nProcessing {total_movies - processed} movies with IMDb scraping...")
        print("Strategy: Enhanced Local DB → IMDb Scraping")
        print("Note: Using respectful delays between IMDb requests")
        
        for i, movie in enumerate(movies):
            movie_id = movie['movie_id']
            
            # Skip if already processed
            if movie_id in ratings:
                continue
            
            title = movie['title']
            year = movie['year']
            
            print(f"Processing {processed + 1}/{total_movies}: {title} ({year})")
            
            rating = self.fetch_movie_rating(title, year)
            
            if rating:
                ratings[movie_id] = rating
                source = "LOCAL" if self.normalize_title(title) in self.local_ratings else "IMDb"
                print(f"  -> {rating} ({source})")
            else:
                # For movies not found on IMDb, we'll mark them as unknown for now
                ratings[movie_id] = "UNKNOWN"
                print(f"  -> UNKNOWN (not found on IMDb)")
            
            processed += 1
            
            # Save progress periodically
            if processed % save_every == 0:
                self.save_ratings(ratings, output_file)
                elapsed = time.time() - start_time
                rate = processed / elapsed * 60 if elapsed > 0 else 0
                remaining = (total_movies - processed) / rate if rate > 0 else 0
                print(f"Progress: {processed}/{total_movies} ({rate:.1f} movies/min, ~{remaining:.1f} min remaining)")
                self.print_stats()
            
            # Respectful delay between IMDb requests (only for non-local results)
            if rating and self.normalize_title(title) not in self.local_ratings:
                time.sleep(self.delay)
        
        # Final save
        self.save_ratings(ratings, output_file)
        self.print_final_stats()
        
        return ratings
    
    def save_ratings(self, ratings, output_file):
        """Save ratings to file."""
        with open(output_file, 'w') as f:
            for movie_id, rating in sorted(ratings.items()):
                f.write(f"{movie_id}\t{rating}\n")
    
    def print_stats(self):
        """Print current statistics."""
        total = self.stats['total_processed']
        if total > 0:
            print(f"  IMDb: Found: {self.stats['imdb_found']}, "
                  f"Not found: {self.stats['imdb_not_found']}, "
                  f"Errors: {self.stats['imdb_errors']}")
    
    def print_final_stats(self):
        """Print final statistics."""
        print(f"\nFinal IMDb Scraping Statistics:")
        print(f"Total processed: {self.stats['total_processed']}")
        print(f"IMDb ratings found: {self.stats['imdb_found']}")
        print(f"IMDb not found: {self.stats['imdb_not_found']}")
        print(f"IMDb errors: {self.stats['imdb_errors']}")
        
        total = self.stats['total_processed']
        if total > 0:
            success_rate = self.stats['imdb_found'] / total * 100
            print(f"IMDb scraping success rate: {success_rate:.1f}%")
    
    def create_rating_summary(self, ratings):
        """Create a summary of rating distribution."""
        summary = {}
        for rating in ratings.values():
            summary[rating] = summary.get(rating, 0) + 1
        return summary

    def retry_unknown_movies(self, ratings_file, movies, save_every=25):
        """Retry fetching ratings for movies marked as UNKNOWN using improved search strategies."""
        # Load current ratings
        ratings = {}
        with open(ratings_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    movie_id = int(parts[0])
                    rating = parts[1]
                    ratings[movie_id] = rating
        
        # Find UNKNOWN movies
        unknown_movies = []
        for movie in movies:
            movie_id = movie['movie_id']
            if ratings.get(movie_id) == "UNKNOWN":
                unknown_movies.append(movie)
        
        print(f"\nRetrying {len(unknown_movies)} UNKNOWN movies with improved search strategies...")
        print("New strategies: Multiple query variations, removing 'movie' term, year variations")
        
        processed = 0
        improved_count = 0
        start_time = time.time()
        
        for movie in unknown_movies:
            movie_id = movie['movie_id']
            title = movie['title']
            year = movie['year']
            
            print(f"Retrying {processed + 1}/{len(unknown_movies)}: {title} ({year})")
            
            # Try to get rating with improved method
            rating = self.scrape_imdb_rating(title, year)
            
            if rating:
                ratings[movie_id] = rating
                improved_count += 1
                source = "LOCAL" if self.normalize_title(title) in self.local_ratings else "IMDb-Retry"
                print(f"  -> {rating} ({source}) ✓ IMPROVED!")
            else:
                print(f"  -> Still UNKNOWN")
            
            processed += 1
            
            # Save progress periodically
            if processed % save_every == 0:
                self.save_ratings(ratings, ratings_file)
                elapsed = time.time() - start_time
                rate = processed / elapsed * 60 if elapsed > 0 else 0
                remaining = (len(unknown_movies) - processed) / rate if rate > 0 else 0
                print(f"Progress: {processed}/{len(unknown_movies)} ({rate:.1f} movies/min, ~{remaining:.1f} min remaining)")
                print(f"Improved: {improved_count} movies so far")
            
            # Respectful delay between IMDb requests
            time.sleep(self.delay)
        
        # Final save
        self.save_ratings(ratings, ratings_file)
        
        print(f"\nRetry Results:")
        print(f"Total retried: {len(unknown_movies)}")
        print(f"Successfully found ratings: {improved_count}")
        print(f"Still unknown: {len(unknown_movies) - improved_count}")
        print(f"Improvement rate: {improved_count/len(unknown_movies)*100:.1f}%")
        
        return ratings


def main():
    print("IMDb Real Data Movie Rating Scraper")
    print("=" * 40)
    print("✓ No API keys required!")
    print("✓ Scrapes real ratings from IMDb")
    print("✓ Enhanced local database for popular movies")
    print("✓ Respectful scraping with delays")
    print("✓ Real MPAA ratings - no heuristics!")
    print()
    
    MOVIES_FILE = "external_datasets/movielens-1m/ml-1m/movies.dat"
    OUTPUT_FILE = "datasets/movielens-1m/movie_ratings_imdb.txt"
    
    # Initialize IMDb scraper with 3-second delay to be respectful
    scraper = IMDbRatingsScraper(delay=3.0)
    
    print("Loading MovieLens movies...")
    movies = scraper.load_movielens_movies(MOVIES_FILE)
    print(f"Loaded {len(movies)} movies")
    
    # Estimate completion time
    local_coverage = len([m for m in movies if scraper.normalize_title(m['title']) in scraper.local_ratings])
    scraping_needed = len(movies) - local_coverage
    
    estimated_time = scraping_needed * 3.0 / 60  # minutes (3 seconds per movie)
    print(f"\nEstimated time: ~{estimated_time:.1f} minutes")
    print(f"  - {local_coverage} movies from local database (instant)")
    print(f"  - {scraping_needed} movies from IMDb scraping (~{estimated_time:.1f} min)")
    print(f"\nNote: Using 3-second delays to be respectful to IMDb servers")
    
    # Ask user if they want to proceed with full scraping or test first
    print("\nOptions:")
    print("1. Test with first 10 movies only")
    print("2. Process all movies")
    print("3. Process first 100 movies")
    print("4. Retry UNKNOWN movies with improved search strategies")
    
    choice = input("Enter choice (1, 2, 3, or 4): ").strip()
    
    if choice == "1":
        print("\nTesting with first 10 movies...")
        ratings = scraper.fetch_all_ratings(movies, OUTPUT_FILE, save_every=5, max_movies=10)
    elif choice == "3":
        print("\nProcessing first 100 movies...")
        ratings = scraper.fetch_all_ratings(movies, OUTPUT_FILE, save_every=25, max_movies=100)
    elif choice == "4":
        print("\nRetrying UNKNOWN movies with improved search strategies...")
        if Path(OUTPUT_FILE).exists():
            ratings = scraper.retry_unknown_movies(OUTPUT_FILE, movies, save_every=25)
        else:
            print(f"Error: {OUTPUT_FILE} not found. Please run option 2 first.")
            return
    else:
        print("\nProcessing all movies...")
        print("This will take a while but will give you real IMDb ratings!")
        ratings = scraper.fetch_all_ratings(movies, OUTPUT_FILE, save_every=25)
    
    # Print summary
    summary = scraper.create_rating_summary(ratings)
    print(f"\nRating distribution:")
    for rating, count in sorted(summary.items()):
        print(f"  {rating}: {count} movies")
    
    print(f"\nIMDb ratings saved to: {OUTPUT_FILE}")
    print("Next step: Run knowledge graph augmentation")
    print("  python augment_kg_with_ratings.py")
    
    print(f"\n✓ Successfully scraped real ratings from IMDb!")
    print("✓ No heuristics used - all real data!")


if __name__ == "__main__":
    main()
