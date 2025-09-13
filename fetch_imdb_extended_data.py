#!/usr/bin/env python3
"""
Extended IMDb Data Fetcher for Knowledge Graph Augmentation
============================================================

This script fetches comprehensive movie metadata from IMDb to create rich knowledge graph relations.
Building on the successful MPAA rating fetcher, this extends to capture:

RELATIONS TO ADD:
- Movie → Director (directed_by)
- Movie → Actor (stars)
- Movie → Genre (belongs_to_genre) 
- Movie → Country (produced_in)
- Movie → Language (spoken_in)
- Movie → Studio (produced_by)
- Movie → Award (won_award, nominated_for)
- Movie → Box_Office (earned)
- Movie → Runtime (has_duration)
- Movie → Plot_Keyword (tagged_with)

KNOWLEDGE GRAPH ENHANCEMENT:
- Creates new entity types: Director, Actor, Country, Language, Studio, Award
- Adds rich relational structure for better recommendations
- Enables content-based filtering beyond genres
- Supports demographic and cultural preferences
"""

import re
import time
import requests
import csv
import urllib.parse
from bs4 import BeautifulSoup
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, asdict

@dataclass
class MovieMetadata:
    """Comprehensive movie metadata structure."""
    movie_id: int
    title: str
    year: int
    imdb_id: str = ""
    directors: List[str] = None
    actors: List[str] = None
    genres: List[str] = None
    countries: List[str] = None
    languages: List[str] = None
    studios: List[str] = None
    runtime_minutes: int = 0
    box_office_gross: str = ""
    plot_keywords: List[str] = None
    awards: List[str] = None
    mpaa_rating: str = "NR"
    imdb_rating: float = 0.0
    imdb_votes: int = 0
    
    def __post_init__(self):
        """Initialize list fields."""
        if self.directors is None:
            self.directors = []
        if self.actors is None:
            self.actors = []
        if self.genres is None:
            self.genres = []
        if self.countries is None:
            self.countries = []
        if self.languages is None:
            self.languages = []
        if self.studios is None:
            self.studios = []
        if self.plot_keywords is None:
            self.plot_keywords = []
        if self.awards is None:
            self.awards = []

class ExtendedIMDbFetcher:
    """Comprehensive IMDb data fetcher for knowledge graph augmentation."""
    
    def __init__(self, delay: float = 2.0, max_actors: int = 5, max_keywords: int = 10):
        """
        Initialize the extended IMDb fetcher.
        
        Args:
            delay: Delay between requests (respectful scraping)
            max_actors: Maximum number of main actors to fetch
            max_keywords: Maximum number of plot keywords to fetch
        """
        self.delay = delay
        self.max_actors = max_actors
        self.max_keywords = max_keywords
        self.session = requests.Session()
        
        # User agents for rotation
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        ]
        
        # Statistics
        self.stats = {
            'total_processed': 0,
            'successful_fetches': 0,
            'failed_fetches': 0,
            'network_errors': 0
        }
        
        # Data storage
        self.data_dir = Path("datasets/imdb_extended_data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def get_random_headers(self) -> Dict[str, str]:
        """Get randomized headers for web scraping."""
        return {
            'User-Agent': random.choice(self.user_agents),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
    
    def search_imdb_movie(self, title: str, year: int) -> Optional[str]:
        """
        Search for movie on IMDb and return IMDb ID.
        
        Args:
            title: Movie title
            year: Release year
            
        Returns:
            IMDb ID (e.g., 'tt0111161') or None if not found
        """
        try:
            # Clean and prepare search query
            clean_title = re.sub(r'[^\w\s]', ' ', title).strip()
            search_query = f"{clean_title} {year}"
            encoded_query = urllib.parse.quote_plus(search_query)
            
            search_url = f"https://www.imdb.com/find/?q={encoded_query}&s=tt&ttype=ft"
            
            response = self.session.get(search_url, headers=self.get_random_headers(), timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Look for movie results
            results = soup.find_all('td', class_='result_text')
            for result in results:
                link = result.find('a')
                if link and link.get('href'):
                    href = link.get('href')
                    # Extract IMDb ID from URL
                    imdb_id_match = re.search(r'/title/(tt\d+)/', href)
                    if imdb_id_match:
                        result_text = result.get_text()
                        # Verify year matches (within 1 year tolerance)
                        year_match = re.search(r'\((\d{4})\)', result_text)
                        if year_match:
                            result_year = int(year_match.group(1))
                            if abs(result_year - year) <= 1:
                                return imdb_id_match.group(1)
            
            return None
            
        except Exception as e:
            print(f"Error searching for {title} ({year}): {e}")
            self.stats['network_errors'] += 1
            return None
    
    def fetch_movie_details(self, imdb_id: str) -> Optional[Dict]:
        """
        Fetch comprehensive movie details from IMDb.
        
        Args:
            imdb_id: IMDb ID (e.g., 'tt0111161')
            
        Returns:
            Dictionary with movie metadata or None if failed
        """
        try:
            movie_url = f"https://www.imdb.com/title/{imdb_id}/"
            
            response = self.session.get(movie_url, headers=self.get_random_headers(), timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Initialize data dictionary
            data = {
                'imdb_id': imdb_id,
                'directors': [],
                'actors': [],
                'genres': [],
                'countries': [],
                'languages': [],
                'studios': [],
                'runtime_minutes': 0,
                'box_office_gross': '',
                'plot_keywords': [],
                'awards': [],
                'mpaa_rating': 'NR',
                'imdb_rating': 0.0,
                'imdb_votes': 0
            }
            
            # Extract directors
            directors_section = soup.find('li', {'data-testid': 'title-pc-principal-credit'})
            if directors_section:
                director_links = directors_section.find_all('a')
                data['directors'] = [link.get_text().strip() for link in director_links[:3]]  # Top 3 directors
            
            # Extract main cast
            cast_section = soup.find('section', {'data-testid': 'title-cast'})
            if cast_section:
                actor_links = cast_section.find_all('a', {'data-testid': 'title-cast-item__actor'})
                data['actors'] = [link.get_text().strip() for link in actor_links[:self.max_actors]]
            
            # Extract genres
            genres_section = soup.find('div', {'data-testid': 'genres'})
            if genres_section:
                genre_links = genres_section.find_all('a')
                data['genres'] = [link.get_text().strip() for link in genre_links]
            
            # Extract runtime
            runtime_section = soup.find('li', {'data-testid': 'title-techspec_runtime'})
            if runtime_section:
                runtime_text = runtime_section.get_text()
                runtime_match = re.search(r'(\d+)\s*min', runtime_text)
                if runtime_match:
                    data['runtime_minutes'] = int(runtime_match.group(1))
            
            # Extract countries
            countries_section = soup.find('li', {'data-testid': 'title-details-origin'})
            if countries_section:
                country_links = countries_section.find_all('a')
                data['countries'] = [link.get_text().strip() for link in country_links]
            
            # Extract languages
            languages_section = soup.find('li', {'data-testid': 'title-details-languages'})
            if languages_section:
                language_links = languages_section.find_all('a')
                data['languages'] = [link.get_text().strip() for link in language_links]
            
            # Extract MPAA rating
            rating_section = soup.find('li', {'data-testid': 'title-details-certificate'})
            if rating_section:
                rating_text = rating_section.get_text()
                for rating in ['G', 'PG', 'PG-13', 'R', 'NC-17']:
                    if rating in rating_text:
                        data['mpaa_rating'] = rating
                        break
            
            # Extract IMDb rating and votes
            rating_section = soup.find('div', {'data-testid': 'hero-rating-bar__aggregate-rating'})
            if rating_section:
                rating_span = rating_section.find('span', class_='sc-bde20123-1')
                if rating_span:
                    try:
                        data['imdb_rating'] = float(rating_span.get_text())
                    except ValueError:
                        pass
            
            # Extract box office (if available)
            box_office_section = soup.find('li', {'data-testid': 'title-boxoffice-cumulativeworldwidegross'})
            if box_office_section:
                data['box_office_gross'] = box_office_section.get_text().strip()
            
            # Extract plot keywords (requires separate request)
            # For now, we'll skip this to keep requests minimal
            
            return data
            
        except Exception as e:
            print(f"Error fetching details for {imdb_id}: {e}")
            self.stats['network_errors'] += 1
            return None
    
    def load_movielens_movies(self, file_path: str = "external_datasets/movielens-1m/ml-1m/movies.dat") -> List[Tuple[int, str, int, List[str]]]:
        """
        Load MovieLens movies data.
        
        Args:
            file_path: Path to movies.dat file
            
        Returns:
            List of tuples (movie_id, title, year, genres)
        """
        movies = []
        
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                for line in f:
                    parts = line.strip().split('::')
                    if len(parts) >= 3:
                        movie_id = int(parts[0])
                        title_with_year = parts[1]
                        genres = parts[2].split('|') if len(parts) > 2 else []
                        
                        # Extract year from title
                        year_match = re.search(r'\((\d{4})\)', title_with_year)
                        if year_match:
                            year = int(year_match.group(1))
                            title = re.sub(r'\s*\(\d{4}\)', '', title_with_year).strip()
                            movies.append((movie_id, title, year, genres))
                        
        except FileNotFoundError:
            print(f"Error: {file_path} not found")
            print("Please ensure MovieLens dataset is properly extracted")
            
        return movies
    
    def fetch_all_movie_data(self, limit: Optional[int] = None, start_from: int = 0) -> None:
        """
        Fetch extended data for all MovieLens movies.
        
        Args:
            limit: Maximum number of movies to process (None for all)
            start_from: Movie index to start from (for resuming)
        """
        print("="*80)
        print("EXTENDED IMDb DATA FETCHER - KNOWLEDGE GRAPH AUGMENTATION")
        print("="*80)
        
        # Load MovieLens movies
        print(f"📚 Loading MovieLens movies...")
        movies = self.load_movielens_movies()
        
        if not movies:
            print("❌ No movies loaded. Please check MovieLens dataset.")
            return
        
        print(f"✅ Loaded {len(movies)} movies from MovieLens")
        
        # Apply limits
        if start_from > 0:
            movies = movies[start_from:]
            print(f"📍 Starting from movie #{start_from}")
            
        if limit:
            movies = movies[:limit]
            print(f"🔢 Processing {len(movies)} movies (limited)")
        
        # Prepare output files
        extended_data_file = self.data_dir / "movie_extended_data.jsonl"
        entities_file = self.data_dir / "new_entities.txt"
        relations_file = self.data_dir / "new_relations.txt"
        
        print(f"\n📁 Output files:")
        print(f"   Extended data: {extended_data_file}")
        print(f"   New entities: {entities_file}")
        print(f"   New relations: {relations_file}")
        
        # Process movies
        print(f"\n🚀 Starting extended data fetch...")
        print(f"   Delay between requests: {self.delay} seconds")
        print(f"   Max actors per movie: {self.max_actors}")
        
        with open(extended_data_file, 'w', encoding='utf-8') as f_data:
            for i, (movie_id, title, year, ml_genres) in enumerate(movies, start_from + 1):
                print(f"\n[{i}/{len(movies) + start_from}] Processing: {title} ({year})")
                
                # Create metadata object
                metadata = MovieMetadata(
                    movie_id=movie_id,
                    title=title,
                    year=year,
                    genres=ml_genres  # Start with MovieLens genres
                )
                
                # Search for IMDb ID
                imdb_id = self.search_imdb_movie(title, year)
                if imdb_id:
                    print(f"   ✅ Found IMDb ID: {imdb_id}")
                    metadata.imdb_id = imdb_id
                    
                    # Add delay between search and details fetch
                    time.sleep(self.delay)
                    
                    # Fetch detailed information
                    details = self.fetch_movie_details(imdb_id)
                    if details:
                        # Update metadata with IMDb data
                        metadata.directors = details['directors']
                        metadata.actors = details['actors']
                        metadata.countries = details['countries']
                        metadata.languages = details['languages']
                        metadata.runtime_minutes = details['runtime_minutes']
                        metadata.box_office_gross = details['box_office_gross']
                        metadata.mpaa_rating = details['mpaa_rating']
                        metadata.imdb_rating = details['imdb_rating']
                        metadata.imdb_votes = details['imdb_votes']
                        
                        # Merge genres (IMDb + MovieLens)
                        imdb_genres = details['genres']
                        all_genres = list(set(ml_genres + imdb_genres))
                        metadata.genres = all_genres
                        
                        self.stats['successful_fetches'] += 1
                        print(f"   ✅ Fetched extended data")
                        print(f"      Directors: {', '.join(metadata.directors[:2])}")
                        print(f"      Main actors: {', '.join(metadata.actors[:3])}")
                        print(f"      Countries: {', '.join(metadata.countries)}")
                        print(f"      MPAA: {metadata.mpaa_rating}")
                        
                    else:
                        self.stats['failed_fetches'] += 1
                        print(f"   ❌ Failed to fetch details")
                else:
                    self.stats['failed_fetches'] += 1
                    print(f"   ❌ IMDb ID not found")
                
                # Save data
                f_data.write(json.dumps(asdict(metadata), ensure_ascii=False) + '\n')
                f_data.flush()
                
                self.stats['total_processed'] += 1
                
                # Progress update every 50 movies
                if i % 50 == 0:
                    self.print_statistics()
                
                # Add delay between movies
                time.sleep(self.delay)
        
        # Final statistics
        print(f"\n" + "="*80)
        print("EXTENDED DATA FETCH COMPLETE")
        print("="*80)
        self.print_statistics()
        
        # Generate entity and relation files
        self.generate_kg_files()
    
    def print_statistics(self) -> None:
        """Print current fetching statistics."""
        total = self.stats['total_processed']
        successful = self.stats['successful_fetches']
        failed = self.stats['failed_fetches']
        
        if total > 0:
            success_rate = (successful / total) * 100
            print(f"\n📊 Progress Statistics:")
            print(f"   Total processed: {total}")
            print(f"   Successful fetches: {successful} ({success_rate:.1f}%)")
            print(f"   Failed fetches: {failed}")
            print(f"   Network errors: {self.stats['network_errors']}")
    
    def generate_kg_files(self) -> None:
        """Generate knowledge graph entity and relation files."""
        print(f"\n🔧 Generating knowledge graph files...")
        
        extended_data_file = self.data_dir / "movie_extended_data.jsonl"
        entities_file = self.data_dir / "new_entities.txt"
        relations_file = self.data_dir / "new_relations.txt"
        
        if not extended_data_file.exists():
            print(f"❌ Extended data file not found: {extended_data_file}")
            return
        
        # Collect all entities and relations
        all_entities = set()
        all_relations = []
        
        entity_counters = {
            'directors': 0,
            'actors': 0,
            'countries': 0,
            'languages': 0,
            'studios': 0
        }
        
        print(f"📖 Reading extended data from {extended_data_file}")
        
        with open(extended_data_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    movie_id = data['movie_id']
                    
                    # Directors
                    for director in data.get('directors', []):
                        if director:
                            director_entity = f"director_{entity_counters['directors']}"
                            all_entities.add(f"{director_entity}\tdirector\t{director}")
                            all_relations.append(f"{movie_id}\tdirected_by\t{director_entity}")
                            entity_counters['directors'] += 1
                    
                    # Actors
                    for actor in data.get('actors', []):
                        if actor:
                            actor_entity = f"actor_{entity_counters['actors']}"
                            all_entities.add(f"{actor_entity}\tactor\t{actor}")
                            all_relations.append(f"{movie_id}\tstars\t{actor_entity}")
                            entity_counters['actors'] += 1
                    
                    # Countries
                    for country in data.get('countries', []):
                        if country:
                            country_entity = f"country_{entity_counters['countries']}"
                            all_entities.add(f"{country_entity}\tcountry\t{country}")
                            all_relations.append(f"{movie_id}\tproduced_in\t{country_entity}")
                            entity_counters['countries'] += 1
                    
                    # Languages
                    for language in data.get('languages', []):
                        if language:
                            language_entity = f"language_{entity_counters['languages']}"
                            all_entities.add(f"{language_entity}\tlanguage\t{language}")
                            all_relations.append(f"{movie_id}\tspoken_in\t{language_entity}")
                            entity_counters['languages'] += 1
                    
                    # MPAA Rating (as entity)
                    mpaa_rating = data.get('mpaa_rating', 'NR')
                    if mpaa_rating != 'NR':
                        all_relations.append(f"{movie_id}\thas_rating\t{mpaa_rating}")
                    
                    # Runtime (as relation with value)
                    runtime = data.get('runtime_minutes', 0)
                    if runtime > 0:
                        all_relations.append(f"{movie_id}\thas_runtime\t{runtime}")
                    
                except json.JSONDecodeError as e:
                    print(f"❌ JSON error on line {line_num}: {e}")
                except Exception as e:
                    print(f"❌ Processing error on line {line_num}: {e}")
        
        # Write entities file
        with open(entities_file, 'w', encoding='utf-8') as f:
            for entity in sorted(all_entities):
                f.write(entity + '\n')
        
        # Write relations file
        with open(relations_file, 'w', encoding='utf-8') as f:
            for relation in all_relations:
                f.write(relation + '\n')
        
        print(f"✅ Generated knowledge graph files:")
        print(f"   Entities: {len(all_entities)} ({entities_file})")
        print(f"   Relations: {len(all_relations)} ({relations_file})")
        print(f"   Directors: {entity_counters['directors']}")
        print(f"   Actors: {entity_counters['actors']}")
        print(f"   Countries: {entity_counters['countries']}")
        print(f"   Languages: {entity_counters['languages']}")


def main():
    """Main execution function."""
    print("Extended IMDb Data Fetcher for Knowledge Graph Augmentation")
    print("=" * 60)
    
    print("\nThis script will fetch comprehensive movie metadata including:")
    print("• Directors and main cast")
    print("• Countries and languages")
    print("• Runtime and box office data")
    print("• Enhanced genre information")
    print("• MPAA ratings and IMDb scores")
    
    print(f"\nRecommended usage:")
    print(f"1. Test run: Fetch first 10 movies")
    print(f"2. Small batch: Fetch first 100 movies")
    print(f"3. Full dataset: All 3,883 movies (6-8 hours)")
    
    # Initialize fetcher
    fetcher = ExtendedIMDbFetcher(delay=2.0, max_actors=5)
    
    # For testing, start with a small number
    print(f"\n🧪 STARTING TEST RUN (first 10 movies)")
    print(f"   Adjust limit in code for larger batches")
    
    fetcher.fetch_all_movie_data(limit=10)

if __name__ == "__main__":
    main()
