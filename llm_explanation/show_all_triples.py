#!/usr/bin/env python3
"""
Script to display all extracted triples for the first few candidate items
"""

import os
import json
from typing import Dict, List

def load_mappings():
    """Load entity and relation mappings"""
    base_path = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset', 'kg')
    
    # Load relation mappings
    relation_map = {}
    with open(os.path.join(base_path, 'relation_list_augmented.txt'), 'r') as f:
        for line in f:
            line = line.strip()
            if line and '\t' in line:
                rel_id, rel_name = line.split('\t', 1)
                relation_map[rel_id] = rel_name
    
    # Load entity mappings
    entity_map = {}
    with open(os.path.join(base_path, 'entity_list.txt'), 'r') as f:
        for line in f:
            line = line.strip()
            if line and '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 3:
                    entity_id, entity_type, entity_name = parts[0], parts[1], parts[2]
                    entity_map[entity_id] = entity_name
    
    return relation_map, entity_map

def convert_triple_to_readable(triple: str, relation_map: Dict, entity_map: Dict) -> str:
    """Convert a triple from IDs to readable names"""
    parts = triple.split()
    if len(parts) < 3:
        return triple
    
    subj_id, rel_id, obj_id = parts[0], parts[1], parts[2]
    
    # Convert subject (usually movie or entity)
    subj_name = entity_map.get(subj_id, f"entity_{subj_id}")
    
    # Convert relation
    rel_name = relation_map.get(rel_id, f"relation_{rel_id}")
    
    # Convert object (entity)
    obj_name = entity_map.get(obj_id, f"entity_{obj_id}")
    
    return f'"{subj_name}" {rel_name} "{obj_name}"'

def fetch_item_triples(item_id: str, kg_path: str) -> List[str]:
    """Extract all relevant triples for an item"""
    triples = []
    
    # Step 1: Get direct triples where item is subject
    direct_triples = []
    tail_entities = set()
    
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0] == item_id:
                direct_triples.append(line)
                tail_entities.add(parts[2])  # Collect tail entities
    
    # Step 2: Get relation 5 triples from tail entities (one level deeper)
    relation_5_triples = []
    
    with open(kg_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[1] == '5':
                # Check if this relation 5 connects from any of our tail entities
                if parts[0] in tail_entities:
                    relation_5_triples.append(line)
    
    # Combine all relevant triples
    all_triples = direct_triples + relation_5_triples
    return all_triples

def load_candidate_items(user_id: int) -> List[str]:
    """Load candidate items for a user"""
    base_path = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset')
    fname = os.path.join(base_path, 'trained_models', 'recommendations', f"candidate_recommendations_user{user_id}.txt")
    
    items = []
    if os.path.exists(fname):
        with open(fname, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip comment lines and empty lines
                if line.startswith('#') or not line:
                    continue
                # Extract movie ID (first part before |)
                if '|' in line:
                    movie_id = line.split('|')[0].strip()
                    items.append(movie_id)
    
    return items[:5]  # Just first 5 items

def main():
    # Setup paths
    base_path = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'modified_dataset')
    kg_path = os.path.join(base_path, 'kg_final.txt')
    
    # Load mappings
    print("Loading mappings...")
    relation_map, entity_map = load_mappings()
    print(f"Loaded {len(relation_map)} relations and {len(entity_map)} entities")
    
    # Load selected user IDs
    selected_users_file = os.path.join(base_path, 'selected_user_ids.json')
    with open(selected_users_file, 'r') as f:
        data = json.load(f)
    user_ids = data['user_profiles'][:2]  # Just first 2 users
    
    print(f"\nProcessing {len(user_ids)} users...")
    
    for user_data in user_ids:
        user_id = user_data['user_id']
        print(f"\n{'='*80}")
        print(f"USER {user_id} - Age: {user_data.get('age', 'N/A')}, Gender: {user_data.get('gender', 'N/A')}")
        print(f"{'='*80}")
        
        # Load candidate items
        candidate_items = load_candidate_items(user_id)
        print(f"Processing {len(candidate_items)} candidate items...")
        
        for i, item_id in enumerate(candidate_items, 1):
            print(f"\n--- ITEM {i}: {item_id} ---")
            
            # Extract triples
            item_triples = fetch_item_triples(item_id, kg_path)
            print(f"Found {len(item_triples)} triples")
            
            if item_triples:
                print("\nRAW TRIPLES:")
                for j, triple in enumerate(item_triples, 1):
                    print(f"  {j:2d}. {triple}")
                
                print("\nREADABLE TRIPLES:")
                for j, triple in enumerate(item_triples, 1):
                    readable = convert_triple_to_readable(triple, relation_map, entity_map)
                    print(f"  {j:2d}. {readable}")
            else:
                print("No triples found for this item!")

if __name__ == "__main__":
    main()
