#!/usr/bin/env python3
"""
Movie List Filter - Create Filtered Dataset for Extended Data Fetching
======================================================================

This script creates a filtered list of movies for which we already have MPAA ratings,
so we only fetch extended IMDb data for movies where we have some data foundation.

Purpose:
- Load existing MPAA ratings (from movie_ratings_imdb.txt)
- Filter MovieLens movies to only include those with known ratings
- Create a focused dataset for extended data fetching
- Avoid wasting time on movies we couldn't find on IMDb

Input: movie_ratings_imdb.txt (from previous rating fetch)
Output: filtered_movies_for_extended_data.txt
"""

import re
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Set

class MovieListFilter:
    """Filters MovieLens movies based on existing MPAA rating data."""
    
    def __init__(self):
        """Initialize the movie list filter."""
        self.data_dir = Path("datasets/imdb_extended_data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Statistics
        self.stats = {
            'total_movielens_movies': 0,
            'movies_with_ratings': 0,
            'movies_without_ratings': 0,
            'coverage_percentage': 0.0
        }
    
    def load_movielens_movies(self, file_path: str = "external_datasets/movielens-1m/ml-1m/movies.dat") -> Dict[int, Tuple[str, int, List[str]]]:
        """
        Load all MovieLens movies.
        
        Args:
            file_path: Path to movies.dat file
            
        Returns:
            Dictionary mapping movie_id -> (title, year, genres)
        """
        movies = {}
        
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
                            movies[movie_id] = (title, year, genres)
                        
        except FileNotFoundError:
            print(f"❌ Error: {file_path} not found")
            print("Please ensure MovieLens dataset is properly extracted")
            
        return movies
    
    def load_existing_ratings(self, file_path: str = "movie_ratings_imdb.txt") -> Set[int]:
        """
        Load existing MPAA ratings to find movies we already have data for.
        
        Args:
            file_path: Path to existing ratings file
            
        Returns:
            Set of movie IDs that have ratings
        """
        movies_with_ratings = set()
        
        rating_files = [
            "movie_ratings_imdb.txt",  # Primary source
            "movie_ratings.txt",       # Fallback
            "datasets/rating_data/movie_ratings.txt"  # Alternative location
        ]
        
        ratings_found = False
        
        for rating_file in rating_files:
            if Path(rating_file).exists():
                print(f"📖 Loading existing ratings from: {rating_file}")
                
                try:
                    with open(rating_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            # Handle different formats
                            if '\t' in line:
                                parts = line.strip().split('\t')
                            elif ',' in line:
                                parts = line.strip().split(',')
                            else:
                                continue
                            
                            if len(parts) >= 3:  # movie_id, title, rating
                                try:
                                    movie_id = int(parts[0])
                                    rating = parts[2].strip()
                                    
                                    # Only include movies with valid ratings (not "NR" or "Not Found")
                                    if rating and rating not in ['NR', 'Not Found', 'Not Rated', '']:
                                        movies_with_ratings.add(movie_id)
                                except ValueError:
                                    continue
                    
                    ratings_found = True
                    break
                    
                except Exception as e:
                    print(f"❌ Error reading {rating_file}: {e}")
        
        if not ratings_found:
            print("❌ No existing rating files found!")
            print("Available files to check:")
            for rating_file in rating_files:
                exists = "✅" if Path(rating_file).exists() else "❌"
                print(f"   {exists} {rating_file}")
            print("\nPlease run fetch_movie_ratings_imdb.py first to generate ratings data.")
            
        return movies_with_ratings
    
    def create_filtered_list(self) -> None:
        """Create filtered movie list with existing ratings."""
        print("="*80)
        print("MOVIE LIST FILTER - Creating Focused Dataset")
        print("="*80)
        
        # Load MovieLens movies
        print("📚 Loading MovieLens movies...")
        all_movies = self.load_movielens_movies()
        self.stats['total_movielens_movies'] = len(all_movies)
        print(f"   ✅ Loaded {len(all_movies)} MovieLens movies")
        
        # Load existing ratings
        print("\n📋 Loading existing MPAA ratings...")
        movies_with_ratings = self.load_existing_ratings()
        self.stats['movies_with_ratings'] = len(movies_with_ratings)
        print(f"   ✅ Found ratings for {len(movies_with_ratings)} movies")
        
        if len(movies_with_ratings) == 0:
            print("\n❌ No movies with ratings found. Cannot create filtered list.")
            return
        
        # Calculate coverage
        if self.stats['total_movielens_movies'] > 0:
            self.stats['coverage_percentage'] = (self.stats['movies_with_ratings'] / self.stats['total_movielens_movies']) * 100
        
        # Create filtered list
        print(f"\n🔧 Creating filtered movie list...")
        filtered_movies = []
        movies_without_ratings = []
        
        for movie_id, (title, year, genres) in all_movies.items():
            if movie_id in movies_with_ratings:
                filtered_movies.append((movie_id, title, year, genres))
            else:
                movies_without_ratings.append((movie_id, title, year))
        
        self.stats['movies_without_ratings'] = len(movies_without_ratings)
        
        # Save filtered list
        filtered_file = self.data_dir / "filtered_movies_for_extended_data.txt"
        with open(filtered_file, 'w', encoding='utf-8') as f:
            f.write("# Filtered MovieLens movies with existing MPAA ratings\n")
            f.write("# Format: movie_id\ttitle\tyear\tgenres\n")
            f.write(f"# Total movies: {len(filtered_movies)}\n")
            f.write(f"# Coverage: {self.stats['coverage_percentage']:.1f}% of MovieLens dataset\n")
            f.write("#\n")
            
            for movie_id, title, year, genres in filtered_movies:
                genres_str = '|'.join(genres)
                f.write(f"{movie_id}\t{title}\t{year}\t{genres_str}\n")
        
        print(f"   ✅ Saved {len(filtered_movies)} movies to {filtered_file}")
        
        # Save excluded list for reference
        excluded_file = self.data_dir / "movies_without_ratings.txt"
        with open(excluded_file, 'w', encoding='utf-8') as f:
            f.write("# MovieLens movies excluded (no MPAA ratings found)\n")
            f.write("# Format: movie_id\ttitle\tyear\n")
            f.write(f"# Total excluded: {len(movies_without_ratings)}\n")
            f.write("#\n")
            
            for movie_id, title, year in movies_without_ratings:
                f.write(f"{movie_id}\t{title}\t{year}\n")
        
        print(f"   📝 Saved {len(movies_without_ratings)} excluded movies to {excluded_file}")
        
        # Print statistics
        self.print_statistics()
        
        # Show sample of filtered movies
        self.show_sample_movies(filtered_movies[:10])
    
    def print_statistics(self) -> None:
        """Print filtering statistics."""
        print(f"\n" + "="*80)
        print("FILTERING STATISTICS")
        print("="*80)
        
        print(f"📊 Dataset Overview:")
        print(f"   Total MovieLens movies: {self.stats['total_movielens_movies']:,}")
        print(f"   Movies with MPAA ratings: {self.stats['movies_with_ratings']:,}")
        print(f"   Movies without ratings: {self.stats['movies_without_ratings']:,}")
        print(f"   Coverage percentage: {self.stats['coverage_percentage']:.1f}%")
        
        print(f"\n🎯 Filtering Results:")
        if self.stats['movies_with_ratings'] > 0:
            print(f"   ✅ Will fetch extended data for {self.stats['movies_with_ratings']:,} movies")
            print(f"   ⏱️ Estimated time (2s per movie): {(self.stats['movies_with_ratings'] * 2) / 3600:.1f} hours")
            print(f"   💾 Expected data volume: High quality, focused dataset")
        else:
            print(f"   ❌ No movies to process - run rating fetcher first")
        
        print(f"\n💡 Benefits of Filtering:")
        print(f"   • Focus on movies we know exist on IMDb")
        print(f"   • Avoid wasting time on unfindable movies")
        print(f"   • Higher success rate for extended data fetching")
        print(f"   • Build on existing rating foundation")
    
    def show_sample_movies(self, sample_movies: List[Tuple]) -> None:
        """Show sample of filtered movies."""
        if not sample_movies:
            return
            
        print(f"\n📋 Sample of Filtered Movies (first 10):")
        print("-" * 80)
        print(f"{'ID':<6} | {'Title':<35} | {'Year':<6} | {'Genres'}")
        print("-" * 80)
        
        for movie_id, title, year, genres in sample_movies:
            title_short = title[:35] if len(title) > 35 else title
            genres_short = ', '.join(genres[:3])  # First 3 genres
            if len(genres) > 3:
                genres_short += "..."
            print(f"{movie_id:<6} | {title_short:<35} | {year:<6} | {genres_short}")
    
    def analyze_coverage_by_year(self) -> None:
        """Analyze rating coverage by movie year."""
        print(f"\n📈 Analyzing coverage by release year...")
        
        # This would require loading both datasets and analyzing
        # For now, we'll skip this detailed analysis
        pass


def main():
    """Main execution function."""
    print("Movie List Filter - Creating Focused Dataset for Extended Data")
    print("=" * 70)
    
    print("\n🎯 Purpose:")
    print("• Filter MovieLens movies to only include those with existing MPAA ratings")
    print("• Create focused dataset for efficient extended data fetching")
    print("• Avoid wasting time on movies we couldn't find on IMDb previously")
    
    print(f"\n📋 Process:")
    print(f"1. Load all MovieLens movies (3,883 total)")
    print(f"2. Load existing MPAA ratings (from previous fetch)")
    print(f"3. Filter to only movies with ratings")
    print(f"4. Save filtered list for extended data fetching")
    
    # Create filter and run
    filter_tool = MovieListFilter()
    filter_tool.create_filtered_list()
    
    print(f"\n✅ Filtering complete!")
    print(f"📁 Output files in: {filter_tool.data_dir}")
    print(f"   • filtered_movies_for_extended_data.txt (main list)")
    print(f"   • movies_without_ratings.txt (excluded movies)")

if __name__ == "__main__":
    main()
