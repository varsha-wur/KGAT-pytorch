#!/usr/bin/env python3
"""
Augment Knowledge Graph with IMDb Data and MPAA Ratings

This script creates an augmented version of the Knowledge Graph by adding:
1. Directors from scraped IMDb data
2. Actors from scraped IMDb data  
3. Countries from scraped IMDb data
4. Content advisory ratings (sex_nudity, violence_gore, profanity, alcohol_drugs, frightening_scenes)
5. MPAA ratings from the filtered IMDb ratings file

The augmented KG will include new entity types and relations.
"""

import json
import os
import sys
import shutil
from collections import defaultdict

def load_scraped_imdb_data(cache_file):
    """Load the scraped IMDb data from JSON cache"""
    try:
        with open(cache_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('movies', {})
    except FileNotFoundError:
        print(f"❌ Error: IMDb cache file not found: {cache_file}")
        return {}
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON in cache file: {e}")
        return {}

def load_mpaa_ratings(ratings_file):
    """Load MPAA ratings from filtered file"""
    mpaa_ratings = {}
    try:
        with open(ratings_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        movie_id, rating = line.split('\t')
                        mpaa_ratings[int(movie_id)] = rating
                    except ValueError:
                        print(f"⚠️  Warning: Invalid line {line_num} in MPAA ratings: {line}")
    except FileNotFoundError:
        print(f"❌ Error: MPAA ratings file not found: {ratings_file}")
    return mpaa_ratings

def load_current_kg(kg_file, entity_file):
    """Load current KG structure"""
    # Load existing entities
    entities = {}
    entity_types = set()
    max_entity_id = 0
    
    try:
        with open(entity_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    entity_id = int(parts[0])
                    entity_type = parts[1]
                    entity_name = parts[2]
                    entities[entity_id] = (entity_type, entity_name)
                    entity_types.add(entity_type)
                    max_entity_id = max(max_entity_id, entity_id)
    except FileNotFoundError:
        print(f"❌ Error: Entity file not found: {entity_file}")
        return {}, set(), 0, []
    
    # Load existing relations
    relations = []
    try:
        with open(kg_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 3:
                    head = int(parts[0])
                    relation = int(parts[1])
                    tail = int(parts[2])
                    relations.append((head, relation, tail))
    except FileNotFoundError:
        print(f"❌ Error: KG file not found: {kg_file}")
        return entities, entity_types, max_entity_id, []
    
    return entities, entity_types, max_entity_id, relations

def get_or_create_entity(entity_name, entity_type, entities_lookup, new_entities, next_entity_id):
    """Get existing entity ID or create new one"""
    lookup_key = (entity_type, entity_name.lower())
    
    if lookup_key in entities_lookup:
        return entities_lookup[lookup_key]
    else:
        entity_id = next_entity_id[0]
        entities_lookup[lookup_key] = entity_id
        new_entities[entity_id] = (entity_type, entity_name)
        next_entity_id[0] += 1
        return entity_id

def augment_kg_with_imdb_data():
    """Main function to augment KG with IMDb data and MPAA ratings"""
    
    # File paths
    base_dir = "datasets/modified_dataset"
    cache_file = f"{base_dir}/imdb_cache/imdb_scraped_data.json"
    mpaa_file = "datasets/movielens-1m/movie_ratings_imdb_filtered.txt"
    
    # Original KG files
    original_kg_file = f"{base_dir}/kg/kg_final.txt"
    original_entity_file = f"{base_dir}/kg/entity_list.txt"
    
    # Create backup directory and copy original files
    backup_dir = f"{base_dir}/kg_backup"
    os.makedirs(backup_dir, exist_ok=True)
    
    print("🔄 CREATING BACKUP OF ORIGINAL KG FILES")
    print("=" * 60)
    
    # Backup original files
    backup_kg_file = f"{backup_dir}/kg_final_original.txt"
    backup_entity_file = f"{backup_dir}/entity_list_original.txt"
    
    print(f"💾 Backing up original KG to {backup_kg_file}...")
    shutil.copy2(original_kg_file, backup_kg_file)
    
    print(f"💾 Backing up original entity list to {backup_entity_file}...")
    shutil.copy2(original_entity_file, backup_entity_file)
    
    # Output files (will overwrite the originals with augmented versions)
    augmented_kg_file = original_kg_file
    augmented_entity_file = original_entity_file
    augmented_relation_file = f"{base_dir}/kg/relation_list_augmented.txt"
    
    print("🔄 AUGMENTING KNOWLEDGE GRAPH WITH IMDB DATA")
    print("=" * 60)
    
    # Load data
    print("📖 Loading scraped IMDb data...")
    imdb_data = load_scraped_imdb_data(cache_file)
    print(f"   ✅ Loaded data for {len(imdb_data)} movies")
    
    print("📖 Loading MPAA ratings...")
    mpaa_ratings = load_mpaa_ratings(mpaa_file)
    print(f"   ✅ Loaded {len(mpaa_ratings)} MPAA ratings")
    
    print("📖 Loading current KG structure...")
    entities, entity_types, max_entity_id, relations = load_current_kg(original_kg_file, original_entity_file)
    print(f"   ✅ Loaded {len(entities)} entities and {len(relations)} relations")
    
    # Setup for new entities and relations
    next_entity_id = [max_entity_id + 1]
    new_entities = {}
    new_relations = []
    entities_lookup = {}
    
    # Create lookup for existing entities
    for entity_id, (entity_type, entity_name) in entities.items():
        entities_lookup[(entity_type, entity_name.lower())] = entity_id
    
    # Define new relation types
    relation_types = {
        'directed_by': 2,        # Movie -> Director
        'has_actor': 3,          # Movie -> Actor
        'target_country': 4,     # Movie -> Country
        'has_mpaa_rating': 5,    # Movie -> MPAA Rating
        'has_content_rating': 6, # Movie -> Content Category (sex_nudity, violence_gore, etc.)
        'has_cr_level': 7        # Content Category -> Severity Level (Mild, Moderate, Severe)
    }
    
    print(f"🎬 Processing IMDb data for {len(imdb_data)} movies...")
    
    processed_count = 0
    relations_added = 0
    
    for movie_id_str, movie_info in imdb_data.items():
        movie_id = int(movie_id_str)
        
        # Skip if no successful data
        if movie_info.get('status') != 'success':
            continue
            
        data = movie_info.get('data', {})
        if not data:
            continue
            
        # Process directors
        directors = data.get('directors', [])
        for director in directors:
            director_entity_id = get_or_create_entity(
                director, 'director', entities_lookup, new_entities, next_entity_id
            )
            new_relations.append((movie_id, relation_types['directed_by'], director_entity_id))
            relations_added += 1
        
        # Process actors
        actors = data.get('actors', [])
        for actor in actors:
            actor_entity_id = get_or_create_entity(
                actor, 'actor', entities_lookup, new_entities, next_entity_id
            )
            new_relations.append((movie_id, relation_types['has_actor'], actor_entity_id))
            relations_added += 1
        
        # Process countries
        countries = data.get('countries', [])
        for country in countries:
            country_entity_id = get_or_create_entity(
                country, 'country', entities_lookup, new_entities, next_entity_id
            )
            new_relations.append((movie_id, relation_types['target_country'], country_entity_id))
            relations_added += 1
        
        # Process content advisory
        content_advisory = data.get('content_advisory', {})
        
        # Create content rating categories and their levels
        content_categories = {
            'sex_nudity': content_advisory.get('sex_nudity'),
            'violence_gore': content_advisory.get('violence_gore'), 
            'profanity': content_advisory.get('profanity'),
            'alcohol_drugs': content_advisory.get('alcohol_drugs'),
            'frightening_scenes': content_advisory.get('frightening_scenes')
        }
        
        for category_name, level in content_categories.items():
            if level and level != 'None':
                # Create content category entity
                category_entity_id = get_or_create_entity(
                    category_name, 'content_category', entities_lookup, new_entities, next_entity_id
                )
                # Movie -> Content Category
                new_relations.append((movie_id, relation_types['has_content_rating'], category_entity_id))
                relations_added += 1
                
                # Create severity level entity
                level_entity_id = get_or_create_entity(
                    level, 'severity_level', entities_lookup, new_entities, next_entity_id
                )
                # Content Category -> Severity Level
                new_relations.append((category_entity_id, relation_types['has_cr_level'], level_entity_id))
                relations_added += 1
        
        processed_count += 1
        
        if processed_count % 100 == 0:
            print(f"   📊 Processed {processed_count} movies, added {relations_added} relations")
    
    print(f"🎬 Processing MPAA ratings for {len(mpaa_ratings)} movies...")
    
    mpaa_relations_added = 0
    for movie_id, rating in mpaa_ratings.items():
        # Create MPAA rating entity
        mpaa_entity_id = get_or_create_entity(
            rating, 'mpaa_rating', entities_lookup, new_entities, next_entity_id
        )
        new_relations.append((movie_id, relation_types['has_mpaa_rating'], mpaa_entity_id))
        mpaa_relations_added += 1
    
    print(f"📊 AUGMENTATION SUMMARY:")
    print(f"   Movies with IMDb data: {processed_count}")
    print(f"   New entities created: {len(new_entities)}")
    print(f"   New IMDb relations: {relations_added}")
    print(f"   New MPAA relations: {mpaa_relations_added}")
    print(f"   Total new relations: {relations_added + mpaa_relations_added}")
    
    # Entity type breakdown
    entity_type_counts = defaultdict(int)
    for entity_type, _ in new_entities.values():
        entity_type_counts[entity_type] += 1
    
    print(f"📊 NEW ENTITY BREAKDOWN:")
    for entity_type, count in sorted(entity_type_counts.items()):
        print(f"   {entity_type}: {count}")
    
    # Write augmented entity list
    print(f"💾 Writing augmented entity list to {augmented_entity_file}...")
    with open(augmented_entity_file, 'w', encoding='utf-8') as f:
        # Write existing entities
        for entity_id in sorted(entities.keys()):
            entity_type, entity_name = entities[entity_id]
            f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        
        # Write new entities
        for entity_id in sorted(new_entities.keys()):
            entity_type, entity_name = new_entities[entity_id]
            f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
    
    # Write augmented relation list
    print(f"💾 Writing augmented relation list to {augmented_relation_file}...")
    with open(augmented_relation_file, 'w', encoding='utf-8') as f:
        f.write("org_id\tremapped_id\n")
        f.write("movie_genre\t0\n")
        f.write("movie_year\t1\n")
        f.write("directed_by\t2\n")
        f.write("has_actor\t3\n")
        f.write("target_country\t4\n")
        f.write("has_mpaa_rating\t5\n")
        f.write("has_content_rating\t6\n")
        f.write("has_cr_level\t7\n")
    
    # Write augmented KG
    print(f"💾 Writing augmented KG to {augmented_kg_file}...")
    with open(augmented_kg_file, 'w', encoding='utf-8') as f:
        # Write existing relations
        for head, relation, tail in relations:
            f.write(f"{head} {relation} {tail}\n")
        
        # Write new relations
        for head, relation, tail in new_relations:
            f.write(f"{head} {relation} {tail}\n")
    
    print("✅ AUGMENTATION COMPLETED!")
    print(f"📁 Backup files:")
    print(f"   Original KG: {backup_kg_file}")
    print(f"   Original Entities: {backup_entity_file}")
    print(f"📁 Augmented files:")
    print(f"   KG: {augmented_kg_file}")
    print(f"   Entities: {augmented_entity_file}")
    print(f"   Relations: {augmented_relation_file}")

if __name__ == "__main__":
    augment_kg_with_imdb_data()
