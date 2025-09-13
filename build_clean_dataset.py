#!/usr/bin/env python3
"""
Clean Dataset Builder - Create Filtered MovieLens Dataset
========================================================

This script creates a completely clean, filtered dataset containing only movies
for which we have MPAA ratings. It rebuilds:

1. Filtered movies.dat (only movies with ratings)
2. Filtered ratings.dat (only ratings for included movies)
3. Filtered users.dat (only users who rated included movies)
4. Clean knowledge graph files (entity_list.txt, kg_final.txt)
5. Remapped IDs for consistency

This creates a self-contained, focused dataset ready for extended data fetching
and knowledge graph augmentation.
"""

import re
import csv
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional
from collections import defaultdict, Counter

class CleanDatasetBuilder:
    """Builds a clean, filtered MovieLens dataset with only rated movies."""
    
    def __init__(self):
        """Initialize the clean dataset builder."""
        
        # Paths
        self.original_data_dir = Path("external_datasets/movielens-1m/ml-1m")
        self.original_kg_dir = Path("datasets/movielens-1m")
        self.clean_data_dir = Path("datasets/modified_dataset")
        self.clean_kg_dir = self.clean_data_dir / "kg"
        
        # Create clean directories
        self.clean_data_dir.mkdir(parents=True, exist_ok=True)
        self.clean_kg_dir.mkdir(parents=True, exist_ok=True)
        
        # Data storage
        self.movies_with_ratings = set()  # Original movie IDs
        self.movie_id_mapping = {}  # original_id -> new_clean_id
        self.reverse_movie_mapping = {}  # new_clean_id -> original_id
        self.user_id_mapping = {}  # original_id -> new_clean_id
        self.reverse_user_mapping = {}  # new_clean_id -> original_id
        
        # Statistics
        self.stats = {
            'original_movies': 0,
            'clean_movies': 0,
            'original_users': 0,
            'clean_users': 0,
            'original_ratings': 0,
            'clean_ratings': 0,
            'original_entities': 0,
            'clean_entities': 0,
            'original_relations': 0,
            'clean_relations': 0
        }
    
    def load_existing_ratings(self) -> Set[int]:
        """Load existing MPAA ratings to identify movies to keep."""
        print("📋 Loading existing MPAA ratings...")
        
        movies_with_ratings = set()
        
        rating_files = [
            "datasets/movielens-1m/movie_ratings_imdb_filtered.txt",
            "datasets/movielens-1m/movie_ratings_imdb.txt",
            "datasets/movielens-1m/movie_ratings_comprehensive.txt", 
            "movie_ratings_imdb.txt",
            "movie_ratings.txt",
            "datasets/rating_data/movie_ratings.txt"
        ]
        
        ratings_found = False
        
        for rating_file in rating_files:
            if Path(rating_file).exists():
                print(f"   📖 Found ratings file: {rating_file}")
                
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
                            
                            if len(parts) >= 2:
                                try:
                                    movie_id = int(parts[0])
                                    # For 2-part format (movie_id, rating)
                                    if len(parts) == 2:
                                        rating = parts[1].strip()
                                    # For 3-part format (movie_id, title, rating)
                                    else:
                                        rating = parts[2].strip()
                                    
                                    # Only include movies with valid ratings
                                    if rating and rating not in ['UNKNOWN', 'NR', 'Not Found', 'Not Rated', '']:
                                        movies_with_ratings.add(movie_id)
                                except ValueError:
                                    continue
                    
                    ratings_found = True
                    break
                    
                except Exception as e:
                    print(f"❌ Error reading {rating_file}: {e}")
        
        if not ratings_found:
            print("❌ No existing rating files found!")
            return set()
        
        print(f"   ✅ Found ratings for {len(movies_with_ratings)} movies")
        return movies_with_ratings
    
    def create_movie_id_mapping(self, movies_with_ratings: Set[int]) -> None:
        """Create mapping from original movie IDs to clean consecutive IDs."""
        print("🔢 Creating movie ID mapping...")
        
        # Sort movie IDs to ensure consistent mapping
        sorted_movie_ids = sorted(movies_with_ratings)
        
        for new_id, original_id in enumerate(sorted_movie_ids, 1):
            self.movie_id_mapping[original_id] = new_id
            self.reverse_movie_mapping[new_id] = original_id
        
        print(f"   ✅ Mapped {len(self.movie_id_mapping)} movies")
        print(f"   📊 Original IDs: {min(sorted_movie_ids)} - {max(sorted_movie_ids)}")
        print(f"   📊 Clean IDs: 1 - {len(sorted_movie_ids)}")
    
    def filter_movies_dat(self) -> None:
        """Create filtered movies.dat with only rated movies."""
        print("🎬 Filtering movies.dat...")
        
        original_file = self.original_data_dir / "movies.dat"
        clean_file = self.clean_data_dir / "movies.dat"
        
        if not original_file.exists():
            print(f"❌ Original movies.dat not found: {original_file}")
            return
        
        movies_written = 0
        
        with open(original_file, 'r', encoding='latin-1') as f_in, \
             open(clean_file, 'w', encoding='latin-1') as f_out:
            
            for line in f_in:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    original_movie_id = int(parts[0])
                    
                    if original_movie_id in self.movie_id_mapping:
                        new_movie_id = self.movie_id_mapping[original_movie_id]
                        # Write with new ID
                        f_out.write(f"{new_movie_id}::{parts[1]}::{parts[2]}\n")
                        movies_written += 1
        
        self.stats['clean_movies'] = movies_written
        print(f"   ✅ Wrote {movies_written} movies to {clean_file}")
    
    def filter_ratings_dat(self) -> Set[int]:
        """Create filtered ratings.dat with only ratings for included movies."""
        print("⭐ Filtering ratings.dat...")
        
        original_file = self.original_data_dir / "ratings.dat"
        clean_file = self.clean_data_dir / "ratings.dat"
        
        if not original_file.exists():
            print(f"❌ Original ratings.dat not found: {original_file}")
            return set()
        
        # First pass: identify users who rated included movies
        users_with_valid_ratings = set()
        valid_ratings = []
        
        with open(original_file, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.strip().split('::')
                if len(parts) >= 4:
                    user_id = int(parts[0])
                    movie_id = int(parts[1])
                    rating = parts[2]
                    timestamp = parts[3]
                    
                    if movie_id in self.movie_id_mapping:
                        users_with_valid_ratings.add(user_id)
                        valid_ratings.append((user_id, movie_id, rating, timestamp))
        
        # Create user ID mapping
        sorted_user_ids = sorted(users_with_valid_ratings)
        for new_id, original_id in enumerate(sorted_user_ids, 1):
            self.user_id_mapping[original_id] = new_id
            self.reverse_user_mapping[new_id] = original_id
        
        # Second pass: write filtered ratings with new IDs
        ratings_written = 0
        
        with open(clean_file, 'w', encoding='latin-1') as f_out:
            for user_id, movie_id, rating, timestamp in valid_ratings:
                new_user_id = self.user_id_mapping[user_id]
                new_movie_id = self.movie_id_mapping[movie_id]
                f_out.write(f"{new_user_id}::{new_movie_id}::{rating}::{timestamp}\n")
                ratings_written += 1
        
        self.stats['clean_users'] = len(users_with_valid_ratings)
        self.stats['clean_ratings'] = ratings_written
        
        print(f"   ✅ Wrote {ratings_written} ratings to {clean_file}")
        print(f"   👥 Included {len(users_with_valid_ratings)} users")
        
        return users_with_valid_ratings
    
    def filter_users_dat(self, users_with_valid_ratings: Set[int]) -> None:
        """Create filtered users.dat with only users who rated included movies."""
        print("👥 Filtering users.dat...")
        
        original_file = self.original_data_dir / "users.dat"
        clean_file = self.clean_data_dir / "users.dat"
        
        if not original_file.exists():
            print(f"❌ Original users.dat not found: {original_file}")
            return
        
        users_written = 0
        
        with open(original_file, 'r', encoding='latin-1') as f_in, \
             open(clean_file, 'w', encoding='latin-1') as f_out:
            
            for line in f_in:
                parts = line.strip().split('::')
                if len(parts) >= 5:
                    original_user_id = int(parts[0])
                    
                    if original_user_id in users_with_valid_ratings:
                        new_user_id = self.user_id_mapping[original_user_id]
                        # Write with new ID
                        f_out.write(f"{new_user_id}::{parts[1]}::{parts[2]}::{parts[3]}::{parts[4]}\n")
                        users_written += 1
        
        print(f"   ✅ Wrote {users_written} users to {clean_file}")
    
    def create_clean_knowledge_graph(self) -> None:
        """Create clean knowledge graph files with new IDs."""
        print("🔗 Creating clean knowledge graph...")
        
        # Load original KG files
        original_entity_file = self.original_kg_dir / "entity_list.txt"
        original_kg_file = self.original_kg_dir / "kg_final.txt"
        
        clean_entity_file = self.clean_kg_dir / "entity_list.txt"
        clean_kg_file = self.clean_kg_dir / "kg_final.txt"
        
        # Create entity mapping
        genre_entities = {}
        movie_entities = {}
        
        # Build remapped_id -> original_id mapping for movies
        movie_remapped_to_original = {}
        
        # Process entities from the original entity list
        if original_entity_file.exists():
            with open(original_entity_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                
                for i, line in enumerate(lines):
                    # Skip header line
                    if i == 0:
                        continue
                        
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        original_id = parts[0]  # Original entity name/ID  
                        remapped_id = parts[1]  # Remapped entity ID
                        entity_type = parts[2]  # Entity type
                        
                        try:
                            remapped_numeric_id = int(remapped_id)
                            
                            if entity_type in ["genre", "year"]:
                                # Include all genres and years using their remapped IDs
                                genre_entities[remapped_id] = (entity_type, original_id)
                            elif entity_type == "movie":
                                original_numeric_id = int(original_id)
                                # Build the remapped -> original mapping
                                movie_remapped_to_original[remapped_numeric_id] = original_numeric_id
                                
                                # For movies, check if this original movie ID is in our clean set
                                if original_numeric_id in self.movie_id_mapping:
                                    new_movie_id = str(self.movie_id_mapping[original_numeric_id])
                                    movie_entities[new_movie_id] = (entity_type, f"movie_{new_movie_id}")
                                    
                        except ValueError:
                            pass
        
        # Write clean entity file
        with open(clean_entity_file, 'w', encoding='utf-8') as f:
            # Write movies
            for entity_id, (entity_type, entity_name) in sorted(movie_entities.items(), key=lambda x: int(x[0])):
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
            
            # Write genres
            for entity_id, (entity_type, entity_name) in genre_entities.items():
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        
        total_clean_entities = len(movie_entities) + len(genre_entities)
        self.stats['clean_entities'] = total_clean_entities
        print(f"   ✅ Wrote {total_clean_entities} entities to {clean_entity_file}")
        
        # Process relations - create them from our clean data instead of mapping original KG
        clean_relations = []
        
        # Create user-movie relations from our clean ratings data
        print("   📊 Creating user-movie relations from ratings...")
        clean_ratings_file = self.clean_data_dir / "ratings.dat"
        if clean_ratings_file.exists():
            with open(clean_ratings_file, 'r', encoding='latin-1') as f:
                for line in f:
                    parts = line.strip().split('::')
                    if len(parts) >= 3:
                        user_id = parts[0]
                        movie_id = parts[1]
                        rating = float(parts[2])
                        
                        # NOTE: User-movie ratings should NOT be in the KG
                        # They belong only in ratings.dat file
                        # Removed: clean_relations.append((user_id, "0", movie_id))
        
        # Create movie-genre relations from movies data
        print("   📊 Creating movie-genre relations from movies...")
        clean_movies_file = self.clean_data_dir / "movies.dat"
        if clean_movies_file.exists():
            with open(clean_movies_file, 'r', encoding='latin-1') as f:
                for line in f:
                    parts = line.strip().split('::')
                    if len(parts) >= 3:
                        movie_id = parts[0]
                        title = parts[1]
                        genres = parts[2].split('|')
                        
                        # Map each genre to the movie
                        for genre in genres:
                            genre = genre.strip()
                            if genre and genre != "(no genres listed)":
                                # Find the genre ID from our entity list
                                for entity_id, (entity_type, entity_name) in genre_entities.items():
                                    if entity_type == "genre" and entity_name == genre:
                                        # Use relation 0 for movie-genre (original MovieLens mapping)
                                        clean_relations.append((movie_id, "0", entity_id))
                                        break
        
        # Create movie-year relations from movies data
        print("   📊 Creating movie-year relations from movies...")
        clean_movies_file = self.clean_data_dir / "movies.dat"
        if clean_movies_file.exists():
            with open(clean_movies_file, 'r', encoding='latin-1') as f:
                for line in f:
                    parts = line.strip().split('::')
                    if len(parts) >= 3:
                        movie_id = parts[0]
                        title = parts[1]
                        
                        # Extract year from title (format: "Title (YYYY)")
                        import re
                        year_match = re.search(r'\((\d{4})\)', title)
                        if year_match:
                            year = year_match.group(1)
                            
                            # Find the year ID from our entity list
                            for entity_id, (entity_type, entity_name) in genre_entities.items():
                                if entity_type == "year" and entity_name == year:
                                    # Use relation 1 for movie-year (original MovieLens mapping)
                                    clean_relations.append((movie_id, "1", entity_id))
                                    break
        
        # Write clean relations file
        with open(clean_kg_file, 'w', encoding='utf-8') as f:
            for head, relation, tail in clean_relations:
                f.write(f"{head} {relation} {tail}\n")
        
        self.stats['clean_relations'] = len(clean_relations)
        print(f"   ✅ Wrote {len(clean_relations)} relations to {clean_kg_file}")
    
    def create_id_mapping_files(self) -> None:
        """Create mapping files for reference."""
        print("🗂️ Creating ID mapping files...")
        
        # Movie ID mapping
        movie_mapping_file = self.clean_data_dir / "movie_id_mapping.txt"
        with open(movie_mapping_file, 'w', encoding='utf-8') as f:
            f.write("# Movie ID Mapping: original_id -> clean_id\n")
            f.write("original_id\tclean_id\n")
            for original_id, clean_id in sorted(self.movie_id_mapping.items()):
                f.write(f"{original_id}\t{clean_id}\n")
        
        # User ID mapping
        user_mapping_file = self.clean_data_dir / "user_id_mapping.txt"
        with open(user_mapping_file, 'w', encoding='utf-8') as f:
            f.write("# User ID Mapping: original_id -> clean_id\n")
            f.write("original_id\tclean_id\n")
            for original_id, clean_id in sorted(self.user_id_mapping.items()):
                f.write(f"{original_id}\t{clean_id}\n")
        
        print(f"   📄 Movie mapping: {movie_mapping_file}")
        print(f"   📄 User mapping: {user_mapping_file}")
    
    def create_filtered_movie_list(self) -> None:
        """Create the filtered movie list for extended data fetching."""
        print("📋 Creating filtered movie list for extended data fetching...")
        
        movies_file = self.clean_data_dir / "movies.dat"
        filtered_list_file = self.clean_data_dir / "filtered_movies_for_extended_data.txt"
        
        if not movies_file.exists():
            print(f"❌ Clean movies.dat not found")
            return
        
        with open(movies_file, 'r', encoding='latin-1') as f_in, \
             open(filtered_list_file, 'w', encoding='utf-8') as f_out:
            
            f_out.write("# Filtered movies for extended IMDb data fetching\n")
            f_out.write("# Format: clean_movie_id\ttitle\tyear\tgenres\toriginal_id\n")
            f_out.write(f"# Total movies: {len(self.movie_id_mapping)}\n")
            f_out.write("#\n")
            
            for line in f_in:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    clean_movie_id = int(parts[0])
                    title_with_year = parts[1]
                    genres = parts[2]
                    
                    # Extract year from title
                    year_match = re.search(r'\((\d{4})\)', title_with_year)
                    if year_match:
                        year = int(year_match.group(1))
                        title = re.sub(r'\s*\(\d{4}\)', '', title_with_year).strip()
                        original_id = self.reverse_movie_mapping[clean_movie_id]
                        
                        f_out.write(f"{clean_movie_id}\t{title}\t{year}\t{genres}\t{original_id}\n")
        
        print(f"   ✅ Created filtered list: {filtered_list_file}")
    
    def create_summary_report(self) -> None:
        """Create comprehensive summary report."""
        print("📊 Creating summary report...")
        
        report_file = self.clean_data_dir / "dataset_summary.txt"
        
        # Calculate original stats
        if (self.original_data_dir / "movies.dat").exists():
            with open(self.original_data_dir / "movies.dat", 'r', encoding='latin-1') as f:
                self.stats['original_movies'] = sum(1 for line in f)
        
        if (self.original_data_dir / "users.dat").exists():
            with open(self.original_data_dir / "users.dat", 'r', encoding='latin-1') as f:
                self.stats['original_users'] = sum(1 for line in f)
        
        if (self.original_data_dir / "ratings.dat").exists():
            with open(self.original_data_dir / "ratings.dat", 'r', encoding='latin-1') as f:
                self.stats['original_ratings'] = sum(1 for line in f)
        
        # Write report
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("CLEAN MOVIELENS DATASET - SUMMARY REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("DATASET REDUCTION:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Movies:  {self.stats['original_movies']:,} → {self.stats['clean_movies']:,} ")
            if self.stats['original_movies'] > 0:
                reduction = (1 - self.stats['clean_movies'] / self.stats['original_movies']) * 100
                f.write(f"(-{reduction:.1f}%)\n")
            else:
                f.write("\n")
            
            f.write(f"Users:   {self.stats['original_users']:,} → {self.stats['clean_users']:,} ")
            if self.stats['original_users'] > 0:
                reduction = (1 - self.stats['clean_users'] / self.stats['original_users']) * 100
                f.write(f"(-{reduction:.1f}%)\n")
            else:
                f.write("\n")
            
            f.write(f"Ratings: {self.stats['original_ratings']:,} → {self.stats['clean_ratings']:,} ")
            if self.stats['original_ratings'] > 0:
                reduction = (1 - self.stats['clean_ratings'] / self.stats['original_ratings']) * 100
                f.write(f"(-{reduction:.1f}%)\n")
            else:
                f.write("\n")
            
            f.write(f"\nKNOWLEDGE GRAPH:\n")
            f.write("-" * 15 + "\n")
            f.write(f"Entities:  {self.stats['clean_entities']:,}\n")
            f.write(f"Relations: {self.stats['clean_relations']:,}\n")
            
            f.write(f"\nFILTERING CRITERIA:\n")
            f.write("-" * 18 + "\n")
            f.write(f"• Only movies with MPAA ratings included\n")
            f.write(f"• Only users who rated included movies\n")
            f.write(f"• Only ratings for included movies\n")
            f.write(f"• Consecutive ID remapping for consistency\n")
            
            f.write(f"\nOUTPUT FILES:\n")
            f.write("-" * 12 + "\n")
            f.write(f"• movies.dat (clean movie data)\n")
            f.write(f"• users.dat (clean user data)\n")
            f.write(f"• ratings.dat (clean rating data)\n")
            f.write(f"• kg/entity_list.txt (clean entities)\n")
            f.write(f"• kg/kg_final.txt (clean relations)\n")
            f.write(f"• movie_id_mapping.txt (ID mappings)\n")
            f.write(f"• user_id_mapping.txt (ID mappings)\n")
            f.write(f"• filtered_movies_for_extended_data.txt (for IMDb fetching)\n")
        
        print(f"   📋 Summary report: {report_file}")
    
    def print_final_statistics(self) -> None:
        """Print final build statistics."""
        print(f"\n" + "="*80)
        print("CLEAN DATASET BUILD COMPLETE")
        print("="*80)
        
        print(f"\n📊 DATASET STATISTICS:")
        print(f"   Movies:  {self.stats['original_movies']:,} → {self.stats['clean_movies']:,}")
        print(f"   Users:   {self.stats['original_users']:,} → {self.stats['clean_users']:,}")
        print(f"   Ratings: {self.stats['original_ratings']:,} → {self.stats['clean_ratings']:,}")
        
        if self.stats['original_movies'] > 0:
            movie_retention = (self.stats['clean_movies'] / self.stats['original_movies']) * 100
            print(f"   Movie retention: {movie_retention:.1f}%")
        
        print(f"\n🔗 KNOWLEDGE GRAPH:")
        print(f"   Entities: {self.stats['clean_entities']:,}")
        print(f"   Relations: {self.stats['clean_relations']:,}")
        
        print(f"\n📁 OUTPUT DIRECTORY:")
        print(f"   {self.clean_data_dir}")
        
        print(f"\n✅ Ready for extended IMDb data fetching!")
        print(f"   Use: filtered_movies_for_extended_data.txt")


def main():
    """Main execution function."""
    print("Clean Dataset Builder - Creating Focused MovieLens Dataset")
    print("=" * 70)
    
    print("\n🎯 Purpose:")
    print("• Create clean dataset with only movies that have MPAA ratings")
    print("• Rebuild user history to include only relevant ratings")
    print("• Remap all IDs to be consecutive and consistent")
    print("• Create clean knowledge graph ready for augmentation")
    
    # Initialize builder
    builder = CleanDatasetBuilder()
    
    # Load existing ratings
    movies_with_ratings = builder.load_existing_ratings()
    
    if not movies_with_ratings:
        print("\n❌ No MPAA ratings found. Please run rating fetcher first.")
        return
    
    # Build clean dataset
    builder.movies_with_ratings = movies_with_ratings
    builder.create_movie_id_mapping(movies_with_ratings)
    builder.filter_movies_dat()
    users_with_valid_ratings = builder.filter_ratings_dat()
    builder.filter_users_dat(users_with_valid_ratings)
    builder.create_clean_knowledge_graph()
    builder.create_id_mapping_files()
    builder.create_filtered_movie_list()
    builder.create_summary_report()
    
    # Print final statistics
    builder.print_final_statistics()

if __name__ == "__main__":
    main()
