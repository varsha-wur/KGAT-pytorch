#!/usr/bin/env python3
"""
Movie Info Extractor for KG_version2
====================================

Extracts all information about a specific movie from the knowledge graph.
Shows direct relations and follows content advisory paths.

Usage: python extract_movie_info.py <movie_id>
Example: python extract_movie_info.py 1
"""

import sys
import os
from typing import Dict, List, Tuple

class MovieInfoExtractor:
    def __init__(self, kg_dir: str = '.'):
        self.kg_dir = kg_dir
        self.entities = {}  # entity_id → (type, name)
        self.relations = {}  # relation_id → relation_name
        self.kg_relations = []  # [(subject, relation, object)]
        
        self.load_data()
    
    def load_data(self):
        """Load entity list, relation mappings, and KG"""
        print(f"Loading data from: {self.kg_dir}")
        
        # Load entities
        entity_file = os.path.join(self.kg_dir, 'entity_list.txt')
        with open(entity_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 3:
                        entity_id = int(parts[0])
                        entity_type = parts[1]
                        entity_name = parts[2]
                        self.entities[entity_id] = (entity_type, entity_name)
        
        # Load relations
        relation_file = os.path.join(self.kg_dir, 'relation_list.txt')
        with open(relation_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t')
                    if len(parts) >= 2:
                        rel_id = int(parts[0])
                        rel_name = parts[1]
                        self.relations[rel_id] = rel_name
        
        # Load KG relations
        kg_file = os.path.join(self.kg_dir, 'kg_final.txt')
        with open(kg_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    if len(parts) >= 3:
                        subj = int(parts[0])
                        rel = int(parts[1])
                        obj = int(parts[2])
                        self.kg_relations.append((subj, rel, obj))
        
        print(f"Loaded {len(self.entities)} entities, {len(self.relations)} relations, {len(self.kg_relations)} KG triples")
    
    def get_entity_info(self, entity_id: int) -> str:
        """Get human-readable entity information"""
        if entity_id in self.entities:
            entity_type, entity_name = self.entities[entity_id]
            return f"{entity_name} ({entity_type})"
        return f"Unknown_Entity_{entity_id}"
    
    def get_relation_name(self, rel_id: int) -> str:
        """Get human-readable relation name"""
        return self.relations.get(rel_id, f"relation_{rel_id}")
    
    def extract_movie_info(self, movie_id: int) -> Dict:
        """Extract all information about a movie"""
        movie_info = {
            'movie_id': movie_id,
            'movie_name': None,
            'direct_relations': {},
            'content_advisory': [],
            'all_triples': []
        }
        
        # Check if movie exists
        if movie_id not in self.entities:
            print(f"Error: Movie ID {movie_id} not found in knowledge graph")
            return movie_info
        
        movie_type, movie_name = self.entities[movie_id]
        if movie_type != 'movie':
            print(f"Error: Entity ID {movie_id} is not a movie (it's a {movie_type})")
            return movie_info
        
        movie_info['movie_name'] = movie_name
        
        # Find all direct relations from movie
        risky_content_entities = []
        
        for subj, rel, obj in self.kg_relations:
            if subj == movie_id:
                rel_name = self.get_relation_name(rel)
                obj_info = self.get_entity_info(obj)
                
                movie_info['all_triples'].append((movie_name, rel_name, obj_info))
                
                # Group by relation type
                if rel_name not in movie_info['direct_relations']:
                    movie_info['direct_relations'][rel_name] = []
                movie_info['direct_relations'][rel_name].append(obj_info)
                
                # Collect risky_content entities for further traversal
                if rel_name == 'has_risky_content':
                    risky_content_entities.append(obj)
        
        # Follow risky_content entities to get content types and severity levels
        for risky_content_id in risky_content_entities:
            risky_content_info = {'entity': self.get_entity_info(risky_content_id)}
            
            for subj, rel, obj in self.kg_relations:
                if subj == risky_content_id:
                    rel_name = self.get_relation_name(rel)
                    obj_info = self.get_entity_info(obj)
                    
                    movie_info['all_triples'].append(
                        (self.get_entity_info(risky_content_id), rel_name, obj_info)
                    )
                    
                    if rel_name == 'has_content_type':
                        risky_content_info['content_type'] = obj_info
                    elif rel_name == 'has_severity_level':
                        risky_content_info['severity'] = obj_info
            
            movie_info['content_advisory'].append(risky_content_info)
        
        return movie_info
    
    def print_movie_info(self, movie_info: Dict):
        """Print formatted movie information"""
        if not movie_info['movie_name']:
            return
        
        print(f"\n{'='*60}")
        print(f"MOVIE INFORMATION")
        print(f"{'='*60}")
        print(f"ID: {movie_info['movie_id']}")
        print(f"Title: {movie_info['movie_name']}")
        
        print(f"\n{'─'*40}")
        print("DIRECT RELATIONS:")
        print(f"{'─'*40}")
        
        relation_order = ['movie_genre', 'movie_year', 'directed_by', 'has_actor', 
                         'from_country', 'has_mpaa_rating', 'has_risky_content']
        
        for rel_name in relation_order:
            if rel_name in movie_info['direct_relations']:
                values = movie_info['direct_relations'][rel_name]
                print(f"{rel_name}:")
                for value in values:
                    print(f"  • {value}")
                print()
        
        # Print any other relations not in the standard order
        for rel_name, values in movie_info['direct_relations'].items():
            if rel_name not in relation_order:
                print(f"{rel_name}:")
                for value in values:
                    print(f"  • {value}")
                print()
        
        if movie_info['content_advisory']:
            print(f"{'─'*40}")
            print("CONTENT ADVISORY DETAILS:")
            print(f"{'─'*40}")
            
            for advisory in movie_info['content_advisory']:
                content_type = advisory.get('content_type', 'Unknown')
                severity = advisory.get('severity', 'Unknown')
                print(f"• {content_type} → {severity}")
        
        print(f"\n{'─'*40}")
        print("ALL KNOWLEDGE GRAPH TRIPLES:")
        print(f"{'─'*40}")
        
        for i, (subj, rel, obj) in enumerate(movie_info['all_triples'], 1):
            print(f"{i:2d}. {subj} → {rel} → {obj}")
        
        print(f"\nTotal triples: {len(movie_info['all_triples'])}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python extract_movie_info.py <movie_id>")
        print("Example: python extract_movie_info.py 1")
        return
    
    try:
        movie_id = int(sys.argv[1])
    except ValueError:
        print("Error: Movie ID must be an integer")
        return
    
    # Initialize extractor
    extractor = MovieInfoExtractor()
    
    # Extract movie information
    movie_info = extractor.extract_movie_info(movie_id)
    
    # Print results
    extractor.print_movie_info(movie_info)

if __name__ == "__main__":
    main()
