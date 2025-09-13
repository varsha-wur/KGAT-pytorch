#!/usr/bin/env python3
"""
Knowledge Graph Version 2 Builder
=================================

Creates a clean knowledge graph with proper RDF-style structure for movie metadata.
Based on the lessons learned from the corrupted KG reconstruction.

Relations:
- Relation 0: movie → genre
- Relation 1: movie → year  
- Relation 2: movie → director
- Relation 3: movie → actor
- Relation 4: movie → country
- Relation 5: movie → mpaa_rating
- Relation 6: movie → risky_content (has_risky_content)
- Relation 7: risky_content → content_type
- Relation 8: risky_content → severity_level

Data Sources:
- movies.dat: Movie titles, genres, years
- imdb_scraped_data.json: Directors, actors, countries, content_advisory
- movie_ratings_imdb_filtered.txt: MPAA ratings
"""

import os
import json
import re
from typing import Dict, List, Tuple, Set

class KGBuilder:
    def __init__(self, base_path: str):
        self.base_path = base_path
        self.kg_relations = []
        self.entities = {}  # entity_name → entity_id
        self.entity_list = []  # [(id, type, name)]
        self.entity_collections = {}  # entity_type → set of entity_names
        self.next_ids = {}  # Will be set after counting
        
        print("KG Builder V2 initialized")
        print("Using two-pass approach: first count entities, then assign optimal ID ranges")
    
    def collect_entity(self, entity_name: str, entity_type: str):
        """Collect entity for counting phase"""
        if entity_type not in self.entity_collections:
            self.entity_collections[entity_type] = set()
        self.entity_collections[entity_type].add(entity_name)
    
    def assign_id_ranges(self):
        """Assign optimal ID ranges based on entity counts"""
        print("\n=== Entity Collection Summary ===")
        
        # Movies are fixed (1-3343)
        current_id = 3344
        
        entity_types = ['genre', 'year', 'director', 'actor', 'country', 'mpaa_rating', 
                       'content_type', 'severity_level', 'risky_content']
        
        for entity_type in entity_types:
            count = len(self.entity_collections.get(entity_type, set()))
            print(f"{entity_type}: {count} entities")
            
            self.next_ids[entity_type] = current_id
            current_id += max(count + 10, 100)  # Add buffer for safety
        
        print("\n=== Assigned ID Ranges ===")
        for entity_type, start_id in self.next_ids.items():
            count = len(self.entity_collections.get(entity_type, set()))
            end_id = start_id + count - 1 if count > 0 else start_id
            print(f"{entity_type}: {start_id}-{end_id} ({count} entities)")
    
    def get_or_create_entity(self, entity_name: str, entity_type: str) -> int:
        """Get existing entity ID or create new one"""
        if entity_name in self.entities:
            return self.entities[entity_name]
        
        if entity_type not in self.next_ids:
            raise ValueError(f"ID range not assigned for entity type: {entity_type}")
        
        entity_id = self.next_ids[entity_type]
        self.next_ids[entity_type] += 1
        self.entities[entity_name] = entity_id
        self.entity_list.append((entity_id, entity_type, entity_name))
        return entity_id
    
    def load_movies_data(self) -> Dict[int, Dict]:
        """Load movies.dat and return movie info"""
        movies_file = os.path.join(self.base_path, 'movies.dat')
        movies = {}
        
        print(f"Loading movies from: {movies_file}")
        
        with open(movies_file, 'r', encoding='latin-1') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('::')
                if len(parts) >= 3:
                    movie_id = int(parts[0])
                    title = parts[1]
                    genres = parts[2].split('|')
                    
                    # Extract year from title
                    year_match = re.search(r'\((\d{4})\)', title)
                    year = int(year_match.group(1)) if year_match else None
                    
                    # Clean title (remove year)
                    clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', title)
                    
                    movies[movie_id] = {
                        'title': clean_title,
                        'year': year,
                        'genres': genres
                    }
        
        print(f"Loaded {len(movies)} movies")
        return movies
    
    def load_imdb_data(self) -> Dict[int, Dict]:
        """Load IMDB scraped data"""
        imdb_file = os.path.join(self.base_path, 'imdb_cache', 'imdb_scraped_data.json')
        
        print(f"Loading IMDB data from: {imdb_file}")
        
        with open(imdb_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract movies data
        movies_data = data.get('movies', {})
        print(f"Loaded IMDB data for {len(movies_data)} movies")
        return movies_data
    
    def load_mpaa_ratings(self) -> Dict[int, str]:
        """Load MPAA ratings"""
        ratings_file = os.path.join(self.base_path, 'movie_ratings_imdb_filtered.txt')
        ratings = {}
        
        print(f"Loading MPAA ratings from: {ratings_file}")
        
        with open(ratings_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split('\t')
                if len(parts) >= 2:
                    movie_id = int(parts[0])
                    rating = parts[1]
                    ratings[movie_id] = rating
        
        print(f"Loaded MPAA ratings for {len(ratings)} movies")
        return ratings
    
    def add_movie_entities(self, movies: Dict[int, Dict]):
        """Add movie entities to entity list"""
        print("Adding movie entities...")
        
        for movie_id, movie_info in movies.items():
            movie_title = movie_info['title']
            self.entities[movie_title] = movie_id
            self.entity_list.append((movie_id, 'movie', movie_title))
        
        print(f"Added {len(movies)} movie entities")
    
    def collect_all_entities(self, movies: Dict[int, Dict], imdb_data: Dict[int, Dict], mpaa_ratings: Dict[int, str]):
        """First pass: collect all entities to determine counts"""
        print("\n=== PHASE 1: Collecting all entities ===")
        
        # Collect genres
        for movie_id, movie_info in movies.items():
            for genre in movie_info['genres']:
                if genre and genre != '(no genres listed)':
                    self.collect_entity(genre, 'genre')
        
        # Collect years
        for movie_id, movie_info in movies.items():
            year = movie_info.get('year')
            if year:
                self.collect_entity(str(year), 'year')
        
        # Collect directors, actors, countries, content advisory
        risky_content_count = 0
        for movie_id, movie_info in movies.items():
            if str(movie_id) in imdb_data:
                movie_imdb = imdb_data[str(movie_id)]
                if 'data' in movie_imdb:
                    data = movie_imdb['data']
                    
                    # Directors
                    if 'directors' in data:
                        for director in data['directors']:
                            if director:
                                self.collect_entity(director, 'director')
                    
                    # Actors
                    if 'actors' in data:
                        for actor in data['actors']:
                            if actor:
                                self.collect_entity(actor, 'actor')
                    
                    # Countries
                    if 'countries' in data:
                        for country in data['countries']:
                            if country:
                                self.collect_entity(country, 'country')
                    
                    # Content advisory
                    if 'content_advisory' in data:
                        content_advisory = data['content_advisory']
                        for content_type, severity in content_advisory.items():
                            if severity and severity.lower() not in ['none', 'unknown', '']:
                                # Collect content types and severities
                                self.collect_entity(content_type, 'content_type')
                                self.collect_entity(severity, 'severity_level')
                                
                                # Count risky content entities (unique per movie+content_type)
                                risky_content_name = f"risky_content_{movie_id}_{content_type}"
                                self.collect_entity(risky_content_name, 'risky_content')
                                risky_content_count += 1
        
        # Collect MPAA ratings
        for movie_id, rating in mpaa_ratings.items():
            self.collect_entity(rating, 'mpaa_rating')
        
        print(f"Estimated risky content entities: {risky_content_count}")
        
        # Now assign ID ranges based on counts
        self.assign_id_ranges()
    
    def build_genre_relations(self, movies: Dict[int, Dict]):
        """Relation 0: movie → genre"""
        print("Building genre relations (relation 0)...")
        
        for movie_id, movie_info in movies.items():
            for genre in movie_info['genres']:
                if genre and genre != '(no genres listed)':
                    genre_id = self.get_or_create_entity(genre, 'genre')
                    self.kg_relations.append((movie_id, 0, genre_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 0])} genre relations")
    
    def build_year_relations(self, movies: Dict[int, Dict]):
        """Relation 1: movie → year"""
        print("Building year relations (relation 1)...")
        
        for movie_id, movie_info in movies.items():
            year = movie_info.get('year')
            if year:
                year_id = self.get_or_create_entity(str(year), 'year')
                self.kg_relations.append((movie_id, 1, year_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 1])} year relations")
    
    def build_director_relations(self, movies: Dict[int, Dict], imdb_data: Dict[int, Dict]):
        """Relation 2: movie → director"""
        print("Building director relations (relation 2)...")
        
        for movie_id, movie_info in movies.items():
            if str(movie_id) in imdb_data:
                movie_imdb = imdb_data[str(movie_id)]
                if 'data' in movie_imdb and 'directors' in movie_imdb['data']:
                    for director in movie_imdb['data']['directors']:
                        if director:
                            director_id = self.get_or_create_entity(director, 'director')
                            self.kg_relations.append((movie_id, 2, director_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 2])} director relations")
    
    def build_actor_relations(self, movies: Dict[int, Dict], imdb_data: Dict[int, Dict]):
        """Relation 3: movie → actor"""
        print("Building actor relations (relation 3)...")
        
        for movie_id, movie_info in movies.items():
            if str(movie_id) in imdb_data:
                movie_imdb = imdb_data[str(movie_id)]
                if 'data' in movie_imdb and 'actors' in movie_imdb['data']:
                    for actor in movie_imdb['data']['actors']:
                        if actor:
                            actor_id = self.get_or_create_entity(actor, 'actor')
                            self.kg_relations.append((movie_id, 3, actor_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 3])} actor relations")
    
    def build_country_relations(self, movies: Dict[int, Dict], imdb_data: Dict[int, Dict]):
        """Relation 4: movie → country"""
        print("Building country relations (relation 4)...")
        
        for movie_id, movie_info in movies.items():
            if str(movie_id) in imdb_data:
                movie_imdb = imdb_data[str(movie_id)]
                if 'data' in movie_imdb and 'countries' in movie_imdb['data']:
                    for country in movie_imdb['data']['countries']:
                        if country:
                            country_id = self.get_or_create_entity(country, 'country')
                            self.kg_relations.append((movie_id, 4, country_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 4])} country relations")
    
    def build_mpaa_rating_relations(self, movies: Dict[int, Dict], mpaa_ratings: Dict[int, str]):
        """Relation 5: movie → mpaa_rating"""
        print("Building MPAA rating relations (relation 5)...")
        
        for movie_id, movie_info in movies.items():
            if movie_id in mpaa_ratings:
                rating = mpaa_ratings[movie_id]
                rating_id = self.get_or_create_entity(rating, 'mpaa_rating')
                self.kg_relations.append((movie_id, 5, rating_id))
        
        print(f"Added {len([r for r in self.kg_relations if r[1] == 5])} MPAA rating relations")
    
    def build_content_advisory_relations(self, movies: Dict[int, Dict], imdb_data: Dict[int, Dict]):
        """Relations 6-8: content advisory using RDF-style structure"""
        print("Building content advisory relations (relations 6-8)...")
        
        risky_content_counter = 0
        
        for movie_id, movie_info in movies.items():
            if str(movie_id) in imdb_data:
                movie_imdb = imdb_data[str(movie_id)]
                if 'data' in movie_imdb and 'content_advisory' in movie_imdb['data']:
                    content_advisory = movie_imdb['data']['content_advisory']
                    
                    # Process each content type
                    for content_type, severity in content_advisory.items():
                        if severity and severity.lower() not in ['none', 'unknown', '']:
                            # Create unique risky_content entity for this movie+content_type
                            risky_content_name = f"risky_content_{movie_id}_{content_type}"
                            risky_content_id = self.get_or_create_entity(risky_content_name, 'risky_content')
                            risky_content_counter += 1
                            
                            # Relation 6: movie → risky_content
                            self.kg_relations.append((movie_id, 6, risky_content_id))
                            
                            # Relation 7: risky_content → content_type
                            content_type_id = self.get_or_create_entity(content_type, 'content_type')
                            self.kg_relations.append((risky_content_id, 7, content_type_id))
                            
                            # Relation 8: risky_content → severity_level
                            severity_id = self.get_or_create_entity(severity, 'severity_level')
                            self.kg_relations.append((risky_content_id, 8, severity_id))
        
        print(f"Added {risky_content_counter} risky content entities")
        print(f"Added {len([r for r in self.kg_relations if r[1] == 6])} has_risky_content relations")
        print(f"Added {len([r for r in self.kg_relations if r[1] == 7])} content_type relations")
        print(f"Added {len([r for r in self.kg_relations if r[1] == 8])} severity_level relations")
    
    def save_kg(self, output_dir: str):
        """Save the knowledge graph and entity list"""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save KG relations
        kg_file = os.path.join(output_dir, 'kg_final.txt')
        print(f"Saving KG to: {kg_file}")
        
        with open(kg_file, 'w') as f:
            for subj, rel, obj in self.kg_relations:
                f.write(f"{subj} {rel} {obj}\n")
        
        # Save entity list
        entity_file = os.path.join(output_dir, 'entity_list.txt')
        print(f"Saving entities to: {entity_file}")
        
        with open(entity_file, 'w', encoding='utf-8') as f:
            for entity_id, entity_type, entity_name in sorted(self.entity_list):
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        
        # Save relation mapping
        relation_file = os.path.join(output_dir, 'relation_list.txt')
        print(f"Saving relation mapping to: {relation_file}")
        
        relations = [
            "0\tmovie_genre",
            "1\tmovie_year",
            "2\tdirected_by",
            "3\thas_actor",
            "4\tfrom_country",
            "5\thas_mpaa_rating",
            "6\thas_risky_content",
            "7\thas_content_type",
            "8\thas_severity_level"
        ]
        
        with open(relation_file, 'w') as f:
            for relation in relations:
                f.write(f"{relation}\n")
        
        # Print statistics
        print("\n=== KG Statistics ===")
        print(f"Total relations: {len(self.kg_relations)}")
        print(f"Total entities: {len(self.entity_list)}")
        
        relation_counts = {}
        for _, rel, _ in self.kg_relations:
            relation_counts[rel] = relation_counts.get(rel, 0) + 1
        
        relation_names = [
            "movie_genre", "movie_year", "directed_by", "has_actor", 
            "from_country", "has_mpaa_rating", "has_risky_content", 
            "has_content_type", "has_severity_level"
        ]
        
        for rel_id, count in sorted(relation_counts.items()):
            rel_name = relation_names[rel_id] if rel_id < len(relation_names) else f"relation_{rel_id}"
            print(f"  Relation {rel_id} ({rel_name}): {count}")
        
        entity_type_counts = {}
        for _, entity_type, _ in self.entity_list:
            entity_type_counts[entity_type] = entity_type_counts.get(entity_type, 0) + 1
        
        print("\nEntity type counts:")
        for entity_type, count in sorted(entity_type_counts.items()):
            print(f"  {entity_type}: {count}")

def main():
    # Paths
    base_path = os.path.join(os.path.dirname(__file__), '..')
    output_dir = os.path.dirname(__file__)
    
    # Fix empty output_dir issue
    if not output_dir:
        output_dir = '.'
    
    print("Starting KG Version 2 construction...")
    print(f"Base path: {base_path}")
    print(f"Output directory: {output_dir}")
    
    # Initialize builder
    builder = KGBuilder(base_path)
    
    # Load data
    movies = builder.load_movies_data()
    imdb_data = builder.load_imdb_data()
    mpaa_ratings = builder.load_mpaa_ratings()
    
    # PHASE 1: Collect all entities and assign optimal ID ranges
    builder.collect_all_entities(movies, imdb_data, mpaa_ratings)
    
    # PHASE 2: Add movie entities and build relations
    print("\n=== PHASE 2: Building knowledge graph ===")
    builder.add_movie_entities(movies)
    
    # Build all relations
    builder.build_genre_relations(movies)
    builder.build_year_relations(movies)
    builder.build_director_relations(movies, imdb_data)
    builder.build_actor_relations(movies, imdb_data)
    builder.build_country_relations(movies, imdb_data)
    builder.build_mpaa_rating_relations(movies, mpaa_ratings)
    builder.build_content_advisory_relations(movies, imdb_data)
    
    # Save results
    builder.save_kg(output_dir)
    
    print("\nKG Version 2 construction completed successfully!")

if __name__ == "__main__":
    main()
