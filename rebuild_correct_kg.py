#!/usr/bin/env python3
"""
Rebuild the Knowledge Graph with correct relation mappings

Original MovieLens KG should have:
- Relation 0: movie → genre
- Relation 1: movie → year

Augmented relations:
- Relation 2: movie → director  
- Relation 3: movie → actor
- Relation 4: movie → country
- Relation 5: movie → mpaa_rating
- Relation 6: movie → risky_content (has_risky_content)
- Relation 7: risky_content → content_type
- Relation 8: risky_content → severity_level
"""

from collections import defaultdict
import os
import json

def main():
    print("🔧 REBUILDING CORRECT KNOWLEDGE GRAPH")
    print("=" * 50)
    
    base_dir = "datasets/modified_dataset"
    entity_file = f"{base_dir}/kg/entity_list.txt"
    movies_file = f"{base_dir}/movies.dat"
    imdb_file = f"{base_dir}/imdb_cache/imdb_scraped_data.json"
    
    # Output files
    correct_kg_file = f"{base_dir}/kg/kg_correct.txt"
    
    print("📖 Loading entities...")
    entities = {}
    entity_name_to_id = {}
    
    with open(entity_file, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                entity_id = int(parts[0])
                entity_type = parts[1]
                entity_name = parts[2]
                entities[entity_id] = (entity_type, entity_name)
                entity_name_to_id[(entity_type, entity_name)] = entity_id
    
    print(f"   ✅ Loaded {len(entities)} entities")
    
    # Collect all relations
    kg_relations = []
    
    print("🎬 Adding movie-genre relations (Relation 0)...")
    genre_count = 0
    
    if os.path.exists(movies_file):
        with open(movies_file, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    movie_id = int(parts[0])
                    title = parts[1]
                    genres = parts[2].split('|')
                    
                    for genre in genres:
                        genre = genre.strip()
                        if genre and genre != "(no genres listed)":
                            # Find genre entity ID
                            genre_entity_id = entity_name_to_id.get(('genre', genre))
                            if genre_entity_id:
                                kg_relations.append((movie_id, 0, genre_entity_id))
                                genre_count += 1
    
    print(f"   ✅ Added {genre_count} movie-genre relations")
    
    print("📅 Adding movie-year relations (Relation 1)...")
    year_count = 0
    
    if os.path.exists(movies_file):
        with open(movies_file, 'r', encoding='latin-1') as f:
            for line in f:
                parts = line.strip().split('::')
                if len(parts) >= 3:
                    movie_id = int(parts[0])
                    title = parts[1]
                    
                    # Extract year from title (format: "Title (YYYY)")
                    if title.endswith(')'):
                        year_part = title.split('(')[-1].rstrip(')')
                        if year_part.isdigit() and len(year_part) == 4:
                            year = year_part
                            # Find year entity ID
                            year_entity_id = entity_name_to_id.get(('year', year))
                            if year_entity_id:
                                kg_relations.append((movie_id, 1, year_entity_id))
                                year_count += 1
    
    print(f"   ✅ Added {year_count} movie-year relations")
    
    print("🎭 Adding augmented relations...")
    
    augmented_counts = defaultdict(int)
    
    # Track unique entities to avoid duplicates
    entity_lookup = {}
    for eid, (etype, ename) in entities.items():
        entity_lookup[(etype, ename.lower())] = eid
    
    next_entity_id = [max(entities.keys()) + 1] if entities else [1]
    
    def get_or_create_entity(entity_name, entity_type):
        """Get existing entity ID or create new one"""
        lookup_key = (entity_type, entity_name.lower())
        if lookup_key in entity_lookup:
            return entity_lookup[lookup_key]
        else:
            entity_id = next_entity_id[0]
            entity_lookup[lookup_key] = entity_id
            entities[entity_id] = (entity_type, entity_name)
            entity_name_to_id[(entity_type, entity_name)] = entity_id
            next_entity_id[0] += 1
            return entity_id
    
    # Load IMDB data
    if os.path.exists(imdb_file):
        print("   📖 Loading IMDB scraped data...")
        with open(imdb_file, 'r', encoding='utf-8') as f:
            imdb_data = json.load(f)
        
        movies_data = imdb_data.get('movies', {})
        print(f"   Found {len(movies_data)} movies in IMDB data")
        
        for movie_id_str, movie_info in movies_data.items():
            try:
                movie_id = int(movie_id_str)
                movie_data = movie_info.get('data', {})
                
                # Directors (Relation 2)
                directors = movie_data.get('directors', [])
                for director in directors:
                    if director:
                        director_entity_id = get_or_create_entity(director, 'director')
                        kg_relations.append((movie_id, 2, director_entity_id))
                        augmented_counts[2] += 1
                
                # Actors (Relation 3)
                actors = movie_data.get('actors', [])
                for actor in actors:
                    if actor:
                        actor_entity_id = get_or_create_entity(actor, 'actor')
                        kg_relations.append((movie_id, 3, actor_entity_id))
                        augmented_counts[3] += 1
                
                # Countries (Relation 4)
                countries = movie_data.get('countries', [])
                for country in countries:
                    if country:
                        country_entity_id = get_or_create_entity(country, 'country')
                        kg_relations.append((movie_id, 4, country_entity_id))
                        augmented_counts[4] += 1
                
                # Content Advisory (Relations 6, 7 & 8) - New Risky Content Structure
                content_advisory = movie_data.get('content_advisory', {})
                if content_advisory:
                    content_categories = {
                        'sex_nudity': content_advisory.get('sex_nudity'),
                        'violence_gore': content_advisory.get('violence_gore'),
                        'profanity': content_advisory.get('profanity'),
                        'alcohol_drugs': content_advisory.get('alcohol_drugs'),
                        'frightening_scenes': content_advisory.get('frightening_scenes')
                    }
                    
                    for category_name, level in content_categories.items():
                        if level and level != 'None':
                            # Create unique risky_content entity for this instance
                            # Each movie gets its own risky_content nodes
                            risky_content_id = next_entity_id[0]
                            risky_content_name = f"risky_content_{risky_content_id}"
                            entities[risky_content_id] = ('risky_content', risky_content_name)
                            next_entity_id[0] += 1
                            
                            # Movie -> Risky Content (Relation 6: has_risky_content)
                            kg_relations.append((movie_id, 6, risky_content_id))
                            augmented_counts[6] += 1
                            
                            # Risky Content -> Content Type (Relation 7)
                            content_type_id = get_or_create_entity(category_name, 'content_type')
                            kg_relations.append((risky_content_id, 7, content_type_id))
                            augmented_counts[7] += 1
                            
                            # Risky Content -> Severity Level (Relation 8)
                            severity_id = get_or_create_entity(level, 'severity_level')
                            kg_relations.append((risky_content_id, 8, severity_id))
                            augmented_counts[8] += 1
            
            except (ValueError, KeyError) as e:
                continue
    
    # Load and add MPAA ratings from the filtered file
    print("🎬 Adding MPAA ratings...")
    mpaa_file = "datasets/movielens-1m/movie_ratings_imdb_filtered.txt"
    mpaa_count = 0
    
    if os.path.exists(mpaa_file):
        with open(mpaa_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line:
                    try:
                        movie_id, rating = line.split('\t')
                        movie_id = int(movie_id)
                        # Create/get MPAA rating entity
                        mpaa_entity_id = get_or_create_entity(rating, 'mpaa_rating')
                        # Movie -> MPAA Rating (Relation 5)
                        kg_relations.append((movie_id, 5, mpaa_entity_id))
                        augmented_counts[5] += 1
                        mpaa_count += 1
                    except ValueError:
                        print(f"⚠️  Warning: Invalid line {line_num} in MPAA ratings: {line}")
    
    print(f"   ✅ Added {mpaa_count} MPAA rating relations")
    
    # Print augmented relation counts
    relation_names = {
        2: 'director', 3: 'actor', 4: 'country', 
        5: 'mpaa_rating', 6: 'risky_content', 7: 'content_type', 8: 'severity_level'
    }
    
    for rel_id, count in augmented_counts.items():
        rel_name = relation_names.get(rel_id, f'relation_{rel_id}')
        print(f"   ✅ Added {count} {rel_name} relations")
    
    print(f"💾 Writing correct KG file...")
    
    # Write the correct KG file
    with open(correct_kg_file, 'w', encoding='utf-8') as f:
        for head, relation, tail in kg_relations:
            f.write(f"{head} {relation} {tail}\n")
    
    print(f"   ✅ Saved to: {correct_kg_file}")
    
    # Write updated entity list if we created new entities
    if len(entities) > len(entity_name_to_id):
        entity_update_file = f"{base_dir}/kg/entity_list.txt"
        print(f"💾 Writing updated entity list...")
        with open(entity_update_file, 'w', encoding='utf-8') as f:
            for entity_id in sorted(entities.keys()):
                entity_type, entity_name = entities[entity_id]
                f.write(f"{entity_id}\t{entity_type}\t{entity_name}\n")
        print(f"   ✅ Updated entities saved to: {entity_update_file}")
    
    # Statistics
    total_relations = len(kg_relations)
    relation_counts = defaultdict(int)
    for _, relation, _ in kg_relations:
        relation_counts[relation] += 1
    
    print(f"\n📊 CORRECT KG STATISTICS:")
    print(f"   Total relations: {total_relations:,}")
    print(f"   Relation breakdown:")
    
    all_relation_names = {
        0: 'movie → genre',
        1: 'movie → year', 
        2: 'movie → director',
        3: 'movie → actor',
        4: 'movie → country',
        5: 'movie → mpaa_rating',
        6: 'movie → risky_content',
        7: 'risky_content → content_type',
        8: 'risky_content → severity_level'
    }
    
    for rel_id in sorted(relation_counts.keys()):
        count = relation_counts[rel_id]
        rel_name = all_relation_names.get(rel_id, f'relation_{rel_id}')
        print(f"      Relation {rel_id} ({rel_name}): {count:,}")
    
    print(f"\n✅ CORRECT KNOWLEDGE GRAPH CREATED!")
    print(f"   🔧 Fixed the corrupted relation 0 issue")
    print(f"   📚 Proper MovieLens + augmented structure with unique risky content nodes")
    print(f"   💾 File: {correct_kg_file}")

if __name__ == "__main__":
    main()
