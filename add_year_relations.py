#!/usr/bin/env python3
"""
Add Missing Year Relations to Knowledge Graph
============================================

This script adds the missing movie→year relations to the knowledge graph.
The year information exists in movies.dat but was not converted to KG relations.
"""

import re
from pathlib import Path
from typing import Dict, Set, List, Tuple

def add_year_relations():
    """Add movie→year relations to the knowledge graph."""
    
    print("🔗 Adding Missing Movie→Year Relations to Knowledge Graph")
    print("="*60)
    
    # File paths
    kg_dir = Path("datasets/modified_dataset/kg")
    entity_file = kg_dir / "entity_list.txt"
    kg_file = kg_dir / "kg_final.txt"
    movies_file = Path("datasets/modified_dataset/movies.dat")
    
    # Backup original files
    kg_backup = kg_file.with_suffix('.txt.backup')
    entity_backup = entity_file.with_suffix('.txt.backup')
    
    if not kg_backup.exists():
        print(f"📦 Creating backup: {kg_backup}")
        with open(kg_file, 'r') as src, open(kg_backup, 'w') as dst:
            dst.write(src.read())
    
    if not entity_backup.exists():
        print(f"📦 Creating backup: {entity_backup}")
        with open(entity_file, 'r') as src, open(entity_backup, 'w') as dst:
            dst.write(src.read())
    
    # Load existing entities
    print("📖 Loading existing entities...")
    entities = {}
    year_entities = {}
    
    with open(entity_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                entity_id = int(parts[0])
                entity_type = parts[1]
                entity_name = parts[2]
                entities[entity_id] = (entity_type, entity_name)
                
                if entity_type == 'year':
                    year_entities[int(entity_name)] = entity_id
    
    print(f"   Found {len(entities)} total entities")
    print(f"   Found {len(year_entities)} year entities: {min(year_entities.keys())} - {max(year_entities.keys())}")
    
    # Extract year information from movies
    print("📖 Extracting year information from movies...")
    movie_years = {}
    
    with open(movies_file, 'r', encoding='utf-8', errors='ignore') as f:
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
                        movie_years[movie_id] = year
    
    print(f"   Extracted years for {len(movie_years)} movies")
    print(f"   Year range: {min(movie_years.values())} - {max(movie_years.values())}")
    
    # Find movies that have years but don't have year relations in KG
    print("🔍 Checking existing relations...")
    existing_relations = set()
    
    with open(kg_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                head = int(parts[0])
                rel_type = int(parts[1])
                tail = int(parts[2])
                existing_relations.add((head, rel_type, tail))
    
    print(f"   Found {len(existing_relations)} existing relations")
    
    # Check which movies need year relations
    movies_needing_year_relations = []
    movies_with_missing_years = []
    
    for movie_id, year in movie_years.items():
        if year in year_entities:
            year_entity_id = year_entities[year]
            # Check if movie→year relation already exists (relation type 2)
            if (movie_id, 2, year_entity_id) not in existing_relations:
                movies_needing_year_relations.append((movie_id, year, year_entity_id))
        else:
            movies_with_missing_years.append((movie_id, year))
    
    print(f"\n📊 Analysis Results:")
    print(f"   Movies needing year relations: {len(movies_needing_year_relations)}")
    print(f"   Movies with missing year entities: {len(movies_with_missing_years)}")
    
    if movies_with_missing_years:
        print(f"\n⚠️  Missing year entities for years:")
        missing_years = sorted(set([year for _, year in movies_with_missing_years]))
        print(f"   {missing_years}")
        
        # Add missing year entities
        print("\n➕ Adding missing year entities...")
        next_entity_id = max(entities.keys()) + 1
        
        new_entities = []
        for year in missing_years:
            new_entities.append((next_entity_id, 'year', str(year)))
            year_entities[year] = next_entity_id
            next_entity_id += 1
        
        # Update movies_needing_year_relations for movies with newly added years
        for movie_id, year in movies_with_missing_years:
            if year in year_entities:
                year_entity_id = year_entities[year]
                movies_needing_year_relations.append((movie_id, year, year_entity_id))
        
        # Write updated entity file
        with open(entity_file, 'w', encoding='utf-8') as f:
            # Write existing entities
            for entity_id, (entity_type, entity_name) in sorted(entities.items()):
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
            
            # Write new year entities
            for entity_id, entity_type, entity_name in new_entities:
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        
        print(f"   Added {len(new_entities)} new year entities")
    
    # Add movie→year relations (relation type 2)
    if movies_needing_year_relations:
        print(f"\n➕ Adding {len(movies_needing_year_relations)} movie→year relations...")
        
        new_relations = []
        for movie_id, year, year_entity_id in movies_needing_year_relations:
            new_relations.append((movie_id, 2, year_entity_id))
        
        # Write updated KG file
        with open(kg_file, 'w', encoding='utf-8') as f:
            # Write existing relations
            for head, rel_type, tail in existing_relations:
                f.write(f"{head} {rel_type} {tail}\n")
            
            # Write new year relations
            for head, rel_type, tail in new_relations:
                f.write(f"{head} {rel_type} {tail}\n")
        
        print(f"   Added {len(new_relations)} movie→year relations (type 2)")
        
        # Update relation type mapping
        relation_types = {
            0: "rated",
            1: "belongs_to",
            2: "released_in"  # New relation type
        }
        
        print(f"\n✅ Updated Knowledge Graph:")
        print(f"   Relation Types:")
        for rel_type, name in relation_types.items():
            print(f"     - Type {rel_type}: {name}")
        
        print(f"\n📈 Statistics:")
        print(f"   Total entities: {len(entities) + len(new_entities) if movies_with_missing_years else len(entities)}")
        print(f"   Total relations: {len(existing_relations) + len(new_relations)}")
        
    else:
        print("\n✅ All movie→year relations already exist!")
    
    print(f"\n🎉 Year relations have been added to the knowledge graph!")
    print(f"   Backups saved as:")
    print(f"   - {kg_backup}")
    print(f"   - {entity_backup}")

if __name__ == "__main__":
    add_year_relations()
