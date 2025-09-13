#!/usr/bin/env python3
"""
Script to augment the MovieLens knowledge graph with MPAA content ratings.
This script will:
1. Load existing movie ratings from the ratings file
2. Create new rating entities (G, PG, PG-13, R, NC-17, NR)
3. Add rating relations to the knowledge graph
4. Update entity mappings and relation mappings
"""

import os
import pandas as pd
from collections import defaultdict
from typing import Dict, Set, Tuple, List

class KnowledgeGraphAugmenter:
    def __init__(self, dataset_path: str):
        """
        Initialize the knowledge graph augmenter.
        
        Args:
            dataset_path: Path to the dataset directory (e.g., "datasets/movielens-1m/")
        """
        self.dataset_path = dataset_path
        self.entity_mappings = {}  # original_id -> remapped_id
        self.entity_types = {}     # remapped_id -> type
        self.rating_entities = {}  # rating -> entity_id
        
    def load_existing_entities(self):
        """Load existing entity mappings from entity_list.txt."""
        entity_file = os.path.join(self.dataset_path, "entity_list.txt")
        
        with open(entity_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('org_id'):
                    parts = line.split()
                    if len(parts) >= 3:
                        org_id = parts[0]
                        remapped_id = int(parts[1])
                        entity_type = parts[2]
                        
                        self.entity_mappings[org_id] = remapped_id
                        self.entity_types[remapped_id] = entity_type
        
        print(f"Loaded {len(self.entity_mappings)} existing entities")
    
    def load_movie_ratings(self, ratings_file: str) -> Dict[int, str]:
        """
        Load movie ratings from the ratings file.
        
        Args:
            ratings_file: Path to movie_ratings.txt file
            
        Returns:
            Dictionary mapping movie_id to rating
        """
        ratings = {}
        
        try:
            with open(ratings_file, 'r') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        movie_id = int(parts[0])
                        rating = parts[1]
                        ratings[movie_id] = rating
        except FileNotFoundError:
            print(f"Warning: Ratings file {ratings_file} not found!")
            return {}
        
        print(f"Loaded ratings for {len(ratings)} movies")
        return ratings
    
    def create_rating_entities(self, movie_ratings: Dict[int, str]) -> Dict[str, int]:
        """
        Create new entity IDs for each unique rating.
        
        Args:
            movie_ratings: Dictionary mapping movie_id to rating
            
        Returns:
            Dictionary mapping rating to new entity_id
        """
        # Get unique ratings
        unique_ratings = set(movie_ratings.values())
        print(f"Found unique ratings: {sorted(unique_ratings)}")
        
        # Get the next available entity ID
        max_entity_id = max(self.entity_types.keys()) if self.entity_types else 0
        next_entity_id = max_entity_id + 1
        
        rating_entities = {}
        for rating in sorted(unique_ratings):
            rating_entities[rating] = next_entity_id
            self.entity_types[next_entity_id] = 'rating'
            next_entity_id += 1
        
        print(f"Created {len(rating_entities)} rating entities:")
        for rating, entity_id in rating_entities.items():
            print(f"  {rating} -> {entity_id}")
        
        return rating_entities
    
    def create_rating_relations(self, movie_ratings: Dict[int, str], 
                              rating_entities: Dict[str, int]) -> List[Tuple[int, int, int]]:
        """
        Create movie-rating relations.
        
        Args:
            movie_ratings: Dictionary mapping movie_id to rating
            rating_entities: Dictionary mapping rating to entity_id
            
        Returns:
            List of (movie_entity_id, relation_id, rating_entity_id) tuples
        """
        relations = []
        relation_id = 2  # Assuming 0=movie-genre, 1=movie-year, 2=movie-rating
        
        for movie_id, rating in movie_ratings.items():
            # Get the remapped movie entity ID
            movie_entity_id = self.entity_mappings.get(str(movie_id))
            
            if movie_entity_id is not None:
                rating_entity_id = rating_entities[rating]
                relations.append((movie_entity_id, relation_id, rating_entity_id))
        
        print(f"Created {len(relations)} movie-rating relations")
        return relations
    
    def update_entity_list(self, rating_entities: Dict[str, int]):
        """Update the entity_list.txt file with new rating entities."""
        entity_file = os.path.join(self.dataset_path, "entity_list.txt")
        
        # Read existing content
        with open(entity_file, 'r') as f:
            existing_lines = f.readlines()
        
        # Add new rating entities
        with open(entity_file, 'w') as f:
            # Write existing content
            f.writelines(existing_lines)
            
            # Add new rating entities
            for rating, entity_id in sorted(rating_entities.items()):
                f.write(f"{rating} {entity_id} rating\n")
        
        print(f"Updated entity_list.txt with {len(rating_entities)} rating entities")
    
    def update_knowledge_graph(self, new_relations: List[Tuple[int, int, int]]):
        """Update the kg_final.txt file with new rating relations."""
        kg_file = os.path.join(self.dataset_path, "kg_final.txt")
        
        # Read existing KG
        existing_relations = []
        with open(kg_file, 'r') as f:
            content = f.read()
            # Handle the embedded newlines issue
            lines = content.replace('\\n', '\n').split('\n')
            for line in lines:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) == 3:
                        try:
                            head = int(parts[0])
                            rel = int(parts[1])
                            tail = int(parts[2])
                            existing_relations.append((head, rel, tail))
                        except ValueError:
                            continue
        
        print(f"Loaded {len(existing_relations)} existing relations")
        
        # Combine with new relations
        all_relations = existing_relations + new_relations
        print(f"Total relations after augmentation: {len(all_relations)}")
        
        # Write updated KG
        with open(kg_file, 'w') as f:
            for head, rel, tail in all_relations:
                f.write(f"{head} {rel} {tail}\n")
        
        print(f"Updated kg_final.txt with {len(new_relations)} new rating relations")
    
    def create_relation_summary(self):
        """Create a summary of relation types in the knowledge graph."""
        kg_file = os.path.join(self.dataset_path, "kg_final.txt")
        
        relation_counts = defaultdict(int)
        
        with open(kg_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 3:
                    try:
                        rel = int(parts[1])
                        relation_counts[rel] += 1
                    except ValueError:
                        continue
        
        print("\nRelation type summary:")
        relation_names = {
            0: "movie-genre",
            1: "movie-year", 
            2: "movie-rating"
        }
        
        for rel_id, count in sorted(relation_counts.items()):
            rel_name = relation_names.get(rel_id, f"relation-{rel_id}")
            print(f"  Relation {rel_id} ({rel_name}): {count} triples")
        
        return relation_counts


def main():
    # Configuration
    DATASET_PATH = "datasets/movielens-1m/"
    RATINGS_FILE = "datasets/movielens-1m/movie_ratings_imdb.txt"
    
    # Check if required files exist
    if not os.path.exists(RATINGS_FILE):
        print(f"Error: Ratings file {RATINGS_FILE} not found!")
        print("Please run fetch_movie_ratings_imdb.py first to generate movie ratings.")
        return
    
    if not os.path.exists(os.path.join(DATASET_PATH, "entity_list.txt")):
        print(f"Error: Entity list file not found in {DATASET_PATH}")
        print("Please ensure the MovieLens dataset has been converted to KGAT format first.")
        return
    
    # Initialize augmenter
    augmenter = KnowledgeGraphAugmenter(DATASET_PATH)
    
    print("Loading existing entities...")
    augmenter.load_existing_entities()
    
    print("Loading movie ratings...")
    movie_ratings = augmenter.load_movie_ratings(RATINGS_FILE)
    
    if not movie_ratings:
        print("No movie ratings found. Exiting.")
        return
    
    print("Creating rating entities...")
    rating_entities = augmenter.create_rating_entities(movie_ratings)
    
    print("Creating rating relations...")
    rating_relations = augmenter.create_rating_relations(movie_ratings, rating_entities)
    
    print("Updating entity list...")
    augmenter.update_entity_list(rating_entities)
    
    print("Updating knowledge graph...")
    augmenter.update_knowledge_graph(rating_relations)
    
    print("Creating relation summary...")
    augmenter.create_relation_summary()
    
    print("\nKnowledge graph augmentation completed!")
    print(f"Added {len(rating_entities)} rating entities and {len(rating_relations)} rating relations")
    
    # Print rating distribution
    rating_dist = defaultdict(int)
    for rating in movie_ratings.values():
        rating_dist[rating] += 1
    
    print("\nRating distribution:")
    for rating, count in sorted(rating_dist.items()):
        print(f"  {rating}: {count} movies")


if __name__ == "__main__":
    main()
