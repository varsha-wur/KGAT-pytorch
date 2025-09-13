#!/usr/bin/env python3
"""
IMDb Data Scraper
================

This script scrapes the following data from IMDb and saves to cache:
- Directors
- Actors  
- Countries
- Content Advisory (Sex & Nudity, Violence & Gore, Profanity, Alcohol/Drugs, Frightening Scenes)

The scraped data is saved to intermediate JSON files for later processing.
"""

import re
import time
import requests
import json
import random
import urllib.parse
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from bs4 import BeautifulSoup
from collections import defaultdict

class IMDbDataScraper:
    """Scrapes IMDb data and saves to intermediate cache files."""
    
    def __init__(self, delay: float = 2.0, max_actors: int = 3):
        """Initialize the IMDb data scraper."""
        self.delay = delay
        self.max_actors = max_actors
        self.session = requests.Session()
        
        # User agents for rotation
        self.user_agents = [
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0',
            'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        ]
        
        # File paths
        self.movies_file = Path("datasets/modified_dataset/movies.dat")
        
        # Intermediate data files for efficient processing
        self.imdb_data_dir = Path("datasets/modified_dataset/imdb_cache")
        self.imdb_data_dir.mkdir(exist_ok=True)
        self.scraped_data_file = self.imdb_data_dir / "imdb_scraped_data.json"
        self.processing_log_file = self.imdb_data_dir / "processing_log.txt"
        
        # Data storage
        self.scraped_movies = {}  # movie_id -> imdb_data
        self.processed_movies = set()  # Track which movies we've processed
        
        # Statistics
        self.stats = {
            'movies_processed': 0,
            'successful_fetches': 0,
            'failed_fetches': 0
        }
        
        # Time tracking for estimates
        self.start_time = None
        self.last_estimate_time = None
    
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
    
    def load_scraped_data(self):
        """Load previously scraped IMDb data if available."""
        if self.scraped_data_file.exists():
            print("📖 Loading previously scraped IMDb data...")
            with open(self.scraped_data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.scraped_movies = data.get('movies', {})
                self.processed_movies = set(data.get('processed_movies', []))
            
            print(f"   ✅ Loaded data for {len(self.scraped_movies)} movies")
            print(f"   📊 {len(self.processed_movies)} movies previously processed")
        else:
            print("📝 No previous scraped data found, starting fresh")
    
    def save_scraped_data(self):
        """Save scraped IMDb data to intermediate file."""
        data = {
            'movies': self.scraped_movies,
            'processed_movies': list(self.processed_movies),
            'timestamp': time.time(),
            'stats': self.stats.copy()
        }
        
        with open(self.scraped_data_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def log_processing_status(self, message: str):
        """Log processing status to file."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(self.processing_log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{timestamp}] {message}\n")
    
    def search_imdb_movie(self, title: str, year: int) -> Optional[str]:
        """Search for movie on IMDb and return IMDb ID."""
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
            result_items = soup.find_all('li', class_='find-result-item')
            if not result_items:
                # Try alternative selector
                result_items = soup.find_all('tr', class_='findResult')
            
            for item in result_items[:3]:  # Check first 3 results
                link = item.find('a')
                if link and '/title/tt' in link.get('href', ''):
                    imdb_id = link['href'].split('/')[2]
                    return imdb_id
            
            return None
            
        except Exception as e:
            print(f"   Search error for {title} ({year}): {e}")
            return None
    
    def fetch_movie_details(self, imdb_id: str) -> Optional[Dict]:
        """Fetch movie details from IMDb page."""
        try:
            url = f"https://www.imdb.com/title/{imdb_id}/"
            response = self.session.get(url, headers=self.get_random_headers(), timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            data = {
                'directors': [],
                'actors': [],
                'countries': [],
                'content_advisory': {
                    'sex_nudity': 'None',
                    'violence_gore': 'None', 
                    'profanity': 'None',
                    'alcohol_drugs': 'None',
                    'frightening_scenes': 'None'
                }
            }
            
            # Extract directors
            directors_section = soup.find('li', {'data-testid': 'title-pc-principal-credit'})
            if directors_section:
                director_links = directors_section.find_all('a')
                data['directors'] = [link.get_text().strip() for link in director_links[:2]]  # Top 2 directors
            
            # Extract main cast
            cast_section = soup.find('section', {'data-testid': 'title-cast'})
            if cast_section:
                actor_links = cast_section.find_all('a', {'data-testid': 'title-cast-item__actor'})
                data['actors'] = [link.get_text().strip() for link in actor_links[:self.max_actors]]
            
            # Extract countries
            countries_section = soup.find('li', {'data-testid': 'title-details-origin'})
            if countries_section:
                country_links = countries_section.find_all('a')
                data['countries'] = [link.get_text().strip() for link in country_links]
            
            # Fetch Parents Guide data
            content_advisory = self.fetch_parents_guide(imdb_id)
            if content_advisory:
                data['content_advisory'] = content_advisory
            
            return data
            
        except Exception as e:
            print(f"   Fetch error for {imdb_id}: {e}")
            return None
    
    def fetch_parents_guide(self, imdb_id: str) -> Optional[Dict]:
        """Fetch parents guide content advisory data from IMDb."""
        try:
            url = f"https://www.imdb.com/title/{imdb_id}/parentalguide"
            response = self.session.get(url, headers=self.get_random_headers(), timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            content_advisory = {
                'sex_nudity': 'None',
                'violence_gore': 'None', 
                'profanity': 'None',
                'alcohol_drugs': 'None',
                'frightening_scenes': 'None'
            }
            
            # Extract severity levels from the page text
            page_text = soup.get_text()
            
            # Look for the pattern "Category:Level" in the text
            patterns = [
                (r'Sex & Nudity:\s*(None|Mild|Moderate|Severe)', 'sex_nudity'),
                (r'Violence & Gore:\s*(None|Mild|Moderate|Severe)', 'violence_gore'),
                (r'Profanity:\s*(None|Mild|Moderate|Severe)', 'profanity'),
                (r'Alcohol, Drugs & Smoking:\s*(None|Mild|Moderate|Severe)', 'alcohol_drugs'),
                (r'Frightening & Intense Scenes:\s*(None|Mild|Moderate|Severe)', 'frightening_scenes')
            ]
            
            for pattern, category in patterns:
                match = re.search(pattern, page_text, re.IGNORECASE)
                if match:
                    severity = match.group(1)
                    content_advisory[category] = severity
            
            return content_advisory
            
        except Exception as e:
            print(f"   Parents guide fetch error for {imdb_id}: {e}")
            return None
    
    def process_movies(self, limit: Optional[int] = None):
        """Process movies and scrape IMDb data."""
        print("\n🎬 Processing movies and scraping IMDb data...")
        
        # Load movies
        movies = []
        with open(self.movies_file, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if '::' in line:
                    parts = line.strip().split('::')
                    if len(parts) >= 2:
                        movie_id = int(parts[0])
                        title_with_year = parts[1]
                        
                        # Extract year from title
                        year_match = re.search(r'\((\d{4})\)', title_with_year)
                        if year_match:
                            year = int(year_match.group(1))
                            title = re.sub(r'\s*\(\d{4}\)', '', title_with_year).strip()
                            movies.append((movie_id, title, year))
        
        if limit:
            movies = movies[:limit]
        
        print(f"   Processing {len(movies)} movies...")
        self.log_processing_status(f"Starting to process {len(movies)} movies")
        
        # Scrape IMDb data and save to intermediate files
        movies_to_scrape = []
        for movie_id, title, year in movies:
            movie_key = str(movie_id)
            if movie_key not in self.scraped_movies:
                movies_to_scrape.append((movie_id, title, year))
        
        if movies_to_scrape:
            print(f"\n📥 Scraping IMDb data for {len(movies_to_scrape)} new movies...")
            self.scrape_imdb_data(movies_to_scrape)
        else:
            print(f"\n✅ All movies already scraped!")
    
    def scrape_imdb_data(self, movies: List[Tuple[int, str, int]]):
        """Scrape IMDb data and save to intermediate storage."""
        # Initialize timing
        self.start_time = time.time()
        
        for i, (movie_id, title, year) in enumerate(movies):
            print(f"\n   [{i+1}/{len(movies)}] Scraping: {title} ({year})")
            movie_key = str(movie_id)
            
            # Search for movie on IMDb
            imdb_id = self.search_imdb_movie(title, year)
            if not imdb_id:
                print(f"      ❌ Not found on IMDb")
                self.stats['failed_fetches'] += 1
                # Store failed attempt
                self.scraped_movies[movie_key] = {
                    'title': title,
                    'year': year,
                    'imdb_id': None,
                    'status': 'not_found',
                    'timestamp': time.time()
                }
                continue
            
            print(f"      🔍 Found: {imdb_id}")
            
            # Fetch movie details
            details = self.fetch_movie_details(imdb_id)
            if not details:
                print(f"      ❌ Failed to fetch details")
                self.stats['failed_fetches'] += 1
                # Store failed attempt
                self.scraped_movies[movie_key] = {
                    'title': title,
                    'year': year,
                    'imdb_id': imdb_id,
                    'status': 'fetch_failed',
                    'timestamp': time.time()
                }
                continue
            
            print(f"      ✅ Fetched: {len(details['directors'])} directors, {len(details['actors'])} actors, {len(details['countries'])} countries")
            
            # Show content advisory summary
            advisory_summary = []
            for category, level in details['content_advisory'].items():
                if level != 'None':
                    advisory_summary.append(f"{category}: {level}")
            if advisory_summary:
                print(f"      📋 Content Advisory: {', '.join(advisory_summary)}")
            else:
                print(f"      📋 Content Advisory: Clean content")
            
            # Store successful scrape
            self.scraped_movies[movie_key] = {
                'title': title,
                'year': year,
                'imdb_id': imdb_id,
                'status': 'success',
                'timestamp': time.time(),
                'data': details
            }
            
            self.stats['successful_fetches'] += 1
            self.stats['movies_processed'] += 1
            
            # Show time estimate every 25 movies
            if (i + 1) % 25 == 0:
                time_estimate = self.get_time_estimate(i + 1, len(movies))
                print(f"      ⏱️  Progress: {i+1}/{len(movies)} movies | ETA: {time_estimate}")
            
            # Save progress every 10 movies
            if (i + 1) % 10 == 0:
                print(f"      💾 Saving progress...")
                self.save_scraped_data()
                self.log_processing_status(f"Scraped {i+1}/{len(movies)} movies")
            
            # Respectful delay
            time.sleep(self.delay)
        
        # Final save
        print(f"\n💾 Saving final scraped data...")
        self.save_scraped_data()
        self.log_processing_status(f"Completed scraping phase: {len(movies)} movies processed")
    
    def get_time_estimate(self, current_index: int, total_movies: int) -> str:
        """Calculate and format estimated time remaining."""
        if not self.start_time:
            return "Calculating..."
        
        elapsed_time = time.time() - self.start_time
        if current_index == 0:
            return "Calculating..."
        
        # Calculate average time per movie
        avg_time_per_movie = elapsed_time / current_index
        remaining_movies = total_movies - current_index
        estimated_remaining_seconds = remaining_movies * avg_time_per_movie
        
        # Format time
        if estimated_remaining_seconds < 60:
            return f"{estimated_remaining_seconds:.0f}s"
        elif estimated_remaining_seconds < 3600:
            minutes = estimated_remaining_seconds / 60
            return f"{minutes:.1f}m"
        else:
            hours = estimated_remaining_seconds / 3600
            return f"{hours:.1f}h"

    def print_final_statistics(self):
        """Print final statistics."""
        print("\n" + "="*60)
        print("🎉 IMDb DATA SCRAPING COMPLETED")
        print("="*60)
        print(f"📊 STATISTICS:")
        print(f"   Movies processed: {self.stats['movies_processed']}")
        print(f"   Successful fetches: {self.stats['successful_fetches']}")
        print(f"   Failed fetches: {self.stats['failed_fetches']}")
        print(f"\n📁 CACHED DATA:")
        print(f"   Cache file: {self.scraped_data_file}")
        print(f"   Log file: {self.processing_log_file}")
        print(f"\n� NEXT STEPS:")
        print(f"   Use 'python view_imdb_cache.py' to inspect the scraped data")

def main():
    """Main function to run the IMDb data scraper."""
    print("🌟 IMDb DATA SCRAPER")
    print("="*40)
    print("Scraping: Directors, Actors, Countries, Content Advisory")
    print("="*40)
    
    # Ask for number of movies to process
    try:
        limit = input("\nHow many movies to process? (Enter for all, or a number): ").strip()
        limit = int(limit) if limit else None
    except ValueError:
        limit = None
    
    scraper = IMDbDataScraper(delay=2.0, max_actors=3)
    
    try:
        scraper.load_scraped_data()
        scraper.process_movies(limit=limit)
        scraper.print_final_statistics()
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Process interrupted by user")
        if scraper.scraped_movies:
            save = input("Save progress so far? (y/n): ").strip().lower()
            if save == 'y':
                scraper.save_scraped_data()
                print("✅ Scraped data saved")
                scraper.print_final_statistics()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        # Save progress if we have any
        if scraper.scraped_movies:
            scraper.save_scraped_data()
            print("✅ Scraped data saved before exit")

if __name__ == "__main__":
    main()
