#!/usr/bin/env python3
"""
Knowledge Graph Augmentation with Extended IMDb Data
====================================================

This script takes the extended IMDb data and integrates it into the MovieLens knowledge graph,
creating new entity types and relations for richer recommendations.

NEW ENTITY TYPES ADDED:
- Directors (director_0, director_1, ...)
- Actors (actor_0, actor_1, ...)
- Countries (country_0, country_1, ...)
- Languages (language_0, language_1, ...)
- MPAA Ratings (G, PG, PG-13, R, NC-17)

NEW RELATION TYPES ADDED:
- directed_by: Movie → Director
- stars: Movie → Actor
- produced_in: Movie → Country
- spoken_in: Movie → Language
- has_rating: Movie → MPAA Rating
- has_runtime: Movie → Runtime (minutes)

KNOWLEDGE GRAPH STRUCTURE:
Original: Movies ↔ Users, Movies ↔ Genres
Extended: Movies ↔ [Users, Genres, Directors, Actors, Countries, Languages, Ratings]
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import defaultdict, Counter

class KnowledgeGraphAugmenter:
    """Augments MovieLens knowledge graph with extended IMDb data."""
    
    def __init__(self):
        """Initialize the knowledge graph augmenter."""
        self.data_dir = Path("datasets/imdb_extended_data")
        self.kg_dir = Path("datasets/movielens-1m")
        
        # Entity and relation tracking
        self.existing_entities = {}  # entity_id -> (type, name)
        self.existing_relations = []  # (head, relation, tail)
        self.new_entities = {}
        self.new_relations = []
        
        # Statistics
        self.stats = {
            'movies_processed': 0,
            'new_entities_added': 0,
            'new_relations_added': 0,
            'directors_added': 0,
            'actors_added': 0,
            'countries_added': 0,
            'languages_added': 0,
            'ratings_added': 0
        }
    
    def load_existing_kg(self) -> None:
        """Load existing MovieLens knowledge graph."""
        print("📚 Loading existing knowledge graph...")
        
        # Load entities
        entity_file = self.kg_dir / "entity_list.txt"
        if entity_file.exists():
            with open(entity_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        entity_id = parts[0]
                        entity_type = parts[1]
                        entity_name = parts[2] if len(parts) > 2 else ""
                        self.existing_entities[entity_id] = (entity_type, entity_name)
        
        print(f"   ✅ Loaded {len(self.existing_entities)} existing entities")
        
        # Load relations
        kg_file = self.kg_dir / "kg_final.txt"
        if kg_file.exists():
            with open(kg_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 3:
                        head, relation, tail = parts[0], parts[1], parts[2]
                        self.existing_relations.append((head, relation, tail))
        
        print(f"   ✅ Loaded {len(self.existing_relations)} existing relations")
        
        # Analyze existing structure
        entity_types = Counter(entity_type for entity_type, _ in self.existing_entities.values())
        relation_types = Counter(relation for _, relation, _ in self.existing_relations)
        
        print(f"\n📊 Existing Knowledge Graph Structure:")
        print(f"   Entity types: {dict(entity_types)}")
        print(f"   Relation types: {dict(relation_types)}")
    
    def load_extended_data(self) -> Dict:
        """Load extended IMDb data."""
        print(f"\n📖 Loading extended IMDb data...")
        
        extended_data_file = self.data_dir / "movie_extended_data.jsonl"
        if not extended_data_file.exists():
            print(f"❌ Extended data file not found: {extended_data_file}")
            print("Please run fetch_imdb_extended_data.py first")
            return {}
        
        extended_data = {}
        movies_with_data = 0
        
        with open(extended_data_file, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    movie_id = str(data['movie_id'])  # Ensure string format
                    extended_data[movie_id] = data
                    
                    # Count movies with meaningful extended data
                    if (data.get('directors') or data.get('actors') or 
                        data.get('countries') or data.get('languages')):
                        movies_with_data += 1
                        
                except json.JSONDecodeError as e:
                    print(f"❌ JSON error: {e}")
        
        print(f"   ✅ Loaded extended data for {len(extended_data)} movies")
        print(f"   📈 {movies_with_data} movies have meaningful extended data")
        
        return extended_data
    
    def create_entity_id(self, entity_type: str, name: str) -> str:
        """Create unique entity ID for new entities."""
        # Clean name for ID generation
        clean_name = name.lower().replace(' ', '_').replace('-', '_')
        clean_name = ''.join(c for c in clean_name if c.isalnum() or c == '_')
        
        # Find next available ID
        base_id = f"{entity_type}_{clean_name}"
        counter = 0
        entity_id = base_id
        
        while (entity_id in self.existing_entities or 
               entity_id in self.new_entities):
            counter += 1
            entity_id = f"{base_id}_{counter}"
        
        return entity_id
    
    def add_new_entity(self, entity_type: str, name: str) -> str:
        """Add new entity and return its ID."""
        entity_id = self.create_entity_id(entity_type, name)
        self.new_entities[entity_id] = (entity_type, name)
        self.stats['new_entities_added'] += 1
        return entity_id
    
    def add_new_relation(self, head: str, relation: str, tail: str) -> None:
        """Add new relation."""
        self.new_relations.append((head, relation, tail))
        self.stats['new_relations_added'] += 1
    
    def process_extended_data(self, extended_data: Dict) -> None:
        """Process extended data and create new entities/relations."""
        print(f"\n🔧 Processing extended data...")
        
        # Track entity name to ID mappings to avoid duplicates
        director_mapping = {}
        actor_mapping = {}
        country_mapping = {}
        language_mapping = {}
        
        for movie_id, data in extended_data.items():
            # Verify movie exists in KG
            if movie_id not in self.existing_entities:
                continue
            
            self.stats['movies_processed'] += 1
            
            # Process directors
            for director_name in data.get('directors', []):
                if director_name and director_name not in director_mapping:
                    director_id = self.add_new_entity('director', director_name)
                    director_mapping[director_name] = director_id
                    self.stats['directors_added'] += 1
                
                if director_name in director_mapping:
                    self.add_new_relation(movie_id, 'directed_by', director_mapping[director_name])
            
            # Process actors
            for actor_name in data.get('actors', []):
                if actor_name and actor_name not in actor_mapping:
                    actor_id = self.add_new_entity('actor', actor_name)
                    actor_mapping[actor_name] = actor_id
                    self.stats['actors_added'] += 1
                
                if actor_name in actor_mapping:
                    self.add_new_relation(movie_id, 'stars', actor_mapping[actor_name])
            
            # Process countries
            for country_name in data.get('countries', []):
                if country_name and country_name not in country_mapping:
                    country_id = self.add_new_entity('country', country_name)
                    country_mapping[country_name] = country_id
                    self.stats['countries_added'] += 1
                
                if country_name in country_mapping:
                    self.add_new_relation(movie_id, 'produced_in', country_mapping[country_name])
            
            # Process languages
            for language_name in data.get('languages', []):
                if language_name and language_name not in language_mapping:
                    language_id = self.add_new_entity('language', language_name)
                    language_mapping[language_name] = language_id
                    self.stats['languages_added'] += 1
                
                if language_name in language_mapping:
                    self.add_new_relation(movie_id, 'spoken_in', language_mapping[language_name])
            
            # Process MPAA rating
            mpaa_rating = data.get('mpaa_rating', 'NR')
            if mpaa_rating != 'NR':
                # Check if MPAA rating entity exists
                rating_id = f"rating_{mpaa_rating.lower().replace('-', '_')}"
                if rating_id not in self.existing_entities and rating_id not in self.new_entities:
                    self.add_new_entity('rating', mpaa_rating)
                    self.stats['ratings_added'] += 1
                
                self.add_new_relation(movie_id, 'has_rating', rating_id)
            
            # Process runtime (as attribute relation)
            runtime = data.get('runtime_minutes', 0)
            if runtime > 0:
                # Create runtime ranges for better clustering
                if runtime < 90:
                    runtime_category = "short"
                elif runtime < 120:
                    runtime_category = "medium"
                elif runtime < 150:
                    runtime_category = "long"
                else:
                    runtime_category = "epic"
                
                runtime_id = f"runtime_{runtime_category}"
                if runtime_id not in self.existing_entities and runtime_id not in self.new_entities:
                    self.add_new_entity('runtime', runtime_category)
                
                self.add_new_relation(movie_id, 'has_runtime', runtime_id)
        
        print(f"   ✅ Processed {self.stats['movies_processed']} movies")
    
    def save_augmented_kg(self) -> None:
        """Save the augmented knowledge graph."""
        print(f"\n💾 Saving augmented knowledge graph...")
        
        # Create backup of original files
        backup_dir = self.kg_dir / "backup_before_augmentation"
        backup_dir.mkdir(exist_ok=True)
        
        original_entity_file = self.kg_dir / "entity_list.txt"
        original_kg_file = self.kg_dir / "kg_final.txt"
        
        if original_entity_file.exists():
            (backup_dir / "entity_list_original.txt").write_text(
                original_entity_file.read_text(encoding='utf-8'), encoding='utf-8'
            )
        
        if original_kg_file.exists():
            (backup_dir / "kg_final_original.txt").write_text(
                original_kg_file.read_text(encoding='utf-8'), encoding='utf-8'
            )
        
        print(f"   📁 Created backup in {backup_dir}")
        
        # Save augmented entity list
        augmented_entity_file = self.kg_dir / "entity_list.txt"
        with open(augmented_entity_file, 'w', encoding='utf-8') as f:
            # Write existing entities
            for entity_id, (entity_type, entity_name) in self.existing_entities.items():
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
            
            # Write new entities
            for entity_id, (entity_type, entity_name) in self.new_entities.items():
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        
        total_entities = len(self.existing_entities) + len(self.new_entities)
        print(f"   ✅ Saved {total_entities} entities to {augmented_entity_file}")
        
        # Save augmented knowledge graph
        augmented_kg_file = self.kg_dir / "kg_final.txt"
        with open(augmented_kg_file, 'w', encoding='utf-8') as f:
            # Write existing relations
            for head, relation, tail in self.existing_relations:
                f.write(f"{head}\t{relation}\t{tail}\n")
            
            # Write new relations
            for head, relation, tail in self.new_relations:
                f.write(f"{head}\t{relation}\t{tail}\n")
        
        total_relations = len(self.existing_relations) + len(self.new_relations)
        print(f"   ✅ Saved {total_relations} relations to {augmented_kg_file}")
        
        # Generate summary files
        self.generate_summary_files()
    
    def generate_summary_files(self) -> None:
        """Generate summary and analysis files."""
        print(f"\n📊 Generating summary files...")
        
        summary_dir = self.data_dir / "augmentation_summary"
        summary_dir.mkdir(exist_ok=True)
        
        # Entity type summary
        entity_summary_file = summary_dir / "entity_summary.txt"
        with open(entity_summary_file, 'w', encoding='utf-8') as f:
            f.write("KNOWLEDGE GRAPH AUGMENTATION - ENTITY SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            # Count entity types
            all_entities = {**self.existing_entities, **self.new_entities}
            entity_type_counts = Counter(entity_type for entity_type, _ in all_entities.values())
            
            f.write("Entity Type Distribution:\n")
            f.write("-" * 25 + "\n")
            for entity_type, count in sorted(entity_type_counts.items()):
                f.write(f"{entity_type:12s}: {count:6d}\n")
            
            f.write(f"\nTotal Entities: {len(all_entities)}\n")
            f.write(f"New Entities Added: {len(self.new_entities)}\n")
        
        # Relation type summary
        relation_summary_file = summary_dir / "relation_summary.txt"
        with open(relation_summary_file, 'w', encoding='utf-8') as f:
            f.write("KNOWLEDGE GRAPH AUGMENTATION - RELATION SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            # Count relation types
            all_relations = self.existing_relations + self.new_relations
            relation_type_counts = Counter(relation for _, relation, _ in all_relations)
            
            f.write("Relation Type Distribution:\n")
            f.write("-" * 30 + "\n")
            for relation_type, count in sorted(relation_type_counts.items()):
                f.write(f"{relation_type:15s}: {count:6d}\n")
            
            f.write(f"\nTotal Relations: {len(all_relations)}\n")
            f.write(f"New Relations Added: {len(self.new_relations)}\n")
        
        # Coverage analysis
        coverage_file = summary_dir / "coverage_analysis.txt"
        with open(coverage_file, 'w', encoding='utf-8') as f:
            f.write("KNOWLEDGE GRAPH AUGMENTATION - COVERAGE ANALYSIS\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Movies with Extended Data: {self.stats['movies_processed']}\n")
            f.write(f"Directors Added: {self.stats['directors_added']}\n")
            f.write(f"Actors Added: {self.stats['actors_added']}\n")
            f.write(f"Countries Added: {self.stats['countries_added']}\n")
            f.write(f"Languages Added: {self.stats['languages_added']}\n")
            f.write(f"Rating Categories Added: {self.stats['ratings_added']}\n")
            f.write(f"\nTotal New Entities: {self.stats['new_entities_added']}\n")
            f.write(f"Total New Relations: {self.stats['new_relations_added']}\n")
        
        print(f"   📋 Entity summary: {entity_summary_file}")
        print(f"   📋 Relation summary: {relation_summary_file}")
        print(f"   📋 Coverage analysis: {coverage_file}")
    
    def print_final_statistics(self) -> None:
        """Print final augmentation statistics."""
        print(f"\n" + "="*80)
        print("KNOWLEDGE GRAPH AUGMENTATION COMPLETE")
        print("="*80)
        
        print(f"\n📊 AUGMENTATION STATISTICS:")
        print(f"   Movies processed: {self.stats['movies_processed']}")
        print(f"   New entities added: {self.stats['new_entities_added']}")
        print(f"   New relations added: {self.stats['new_relations_added']}")
        
        print(f"\n🎬 NEW ENTITY BREAKDOWN:")
        print(f"   Directors: {self.stats['directors_added']}")
        print(f"   Actors: {self.stats['actors_added']}")
        print(f"   Countries: {self.stats['countries_added']}")
        print(f"   Languages: {self.stats['languages_added']}")
        print(f"   Rating categories: {self.stats['ratings_added']}")
        
        print(f"\n🔗 KNOWLEDGE GRAPH ENHANCEMENT:")
        total_entities = len(self.existing_entities) + len(self.new_entities)
        total_relations = len(self.existing_relations) + len(self.new_relations)
        
        print(f"   Total entities: {total_entities}")
        print(f"   Total relations: {total_relations}")
        
        if len(self.existing_entities) > 0:
            entity_growth = (len(self.new_entities) / len(self.existing_entities)) * 100
            print(f"   Entity growth: +{entity_growth:.1f}%")
        
        if len(self.existing_relations) > 0:
            relation_growth = (len(self.new_relations) / len(self.existing_relations)) * 100
            print(f"   Relation growth: +{relation_growth:.1f}%")
        
        print(f"\n✅ Knowledge graph successfully augmented!")
        print(f"   Ready for enhanced recommendations with richer metadata")


def main():
    """Main execution function."""
    print("Knowledge Graph Augmentation with Extended IMDb Data")
    print("=" * 60)
    
    # Initialize augmenter
    augmenter = KnowledgeGraphAugmenter()
    
    # Load existing knowledge graph
    augmenter.load_existing_kg()
    
    # Load extended IMDb data
    extended_data = augmenter.load_extended_data()
    
    if not extended_data:
        print("\n❌ No extended data available.")
        print("Please run fetch_imdb_extended_data.py first to collect IMDb data.")
        return
    
    # Process and augment
    augmenter.process_extended_data(extended_data)
    
    # Save augmented knowledge graph
    augmenter.save_augmented_kg()
    
    # Print final statistics
    augmenter.print_final_statistics()

if __name__ == "__main__":
    main()
