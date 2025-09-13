#!/usr/bin/env python
"""
MovieLens 1M to KGAT Format Converter
Converts MovieLens 1M dataset to KGAT's expected format with knowledge graph
"""

import os
import pandas as pd
import numpy as np
from collections import defaultdict
import re

def parse_movielens_data(input_dir, output_dir):
    """Convert MovieLens 1M to KGAT format"""
    
    print("🎬 MOVIELENS 1M TO KGAT CONVERTER")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Load MovieLens data
    print("📂 Loading MovieLens data...")
    
    # Load ratings: UserID::MovieID::Rating::Timestamp
    ratings_df = pd.read_csv(
        os.path.join(input_dir, 'ratings.dat'), 
        sep='::', 
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        engine='python'
    )
    
    # Load movies: MovieID::Title::Genres
    movies_df = pd.read_csv(
        os.path.join(input_dir, 'movies.dat'), 
        sep='::', 
        names=['movie_id', 'title', 'genres'],
        engine='python',
        encoding='latin-1'
    )
    
    # Load users: UserID::Gender::Age::Occupation::Zip-code
    users_df = pd.read_csv(
        os.path.join(input_dir, 'users.dat'), 
        sep='::', 
        names=['user_id', 'gender', 'age', 'occupation', 'zipcode'],
        engine='python'
    )
    
    print(f"✅ Loaded data:")
    print(f"   • Ratings: {len(ratings_df):,} interactions")
    print(f"   • Movies: {len(movies_df):,} items")
    print(f"   • Users: {len(users_df):,} users")
    
    # 2. Filter interactions (keep ratings >= 4 as positive interactions)
    print(f"\\n🔍 Filtering positive interactions (rating >= 4)...")
    positive_ratings = ratings_df[ratings_df['rating'] >= 4].copy()
    print(f"✅ Positive interactions: {len(positive_ratings):,} ({len(positive_ratings)/len(ratings_df)*100:.1f}%)")
    
    # 3. Create user and item mappings (0-indexed for KGAT)
    print(f"\\n🗺️  Creating ID mappings...")
    
    # Get unique users and movies from positive interactions
    unique_users = sorted(positive_ratings['user_id'].unique())
    unique_movies = sorted(positive_ratings['movie_id'].unique())
    
    # Create 0-indexed mappings
    user_mapping = {original_id: idx for idx, original_id in enumerate(unique_users)}
    movie_mapping = {original_id: idx for idx, original_id in enumerate(unique_movies)}
    
    # Reverse mappings for output files
    user_id_mapping = {idx: original_id for original_id, idx in user_mapping.items()}
    movie_id_mapping = {idx: original_id for original_id, idx in movie_mapping.items()}
    
    print(f"✅ Mapped {len(user_mapping)} users and {len(movie_mapping)} movies")
    
    # 4. Convert interactions to KGAT format
    print(f"\\n📊 Converting interactions...")
    
    # Map to 0-indexed IDs
    positive_ratings['user_idx'] = positive_ratings['user_id'].map(user_mapping)
    positive_ratings['movie_idx'] = positive_ratings['movie_id'].map(movie_mapping)
    
    # Sort by timestamp for train/test split
    positive_ratings = positive_ratings.sort_values('timestamp')
    
    # Train/test split (80/20)
    n_interactions = len(positive_ratings)
    train_size = int(0.8 * n_interactions)
    
    train_data = positive_ratings[:train_size]
    test_data = positive_ratings[train_size:]
    
    print(f"✅ Split: {len(train_data):,} train, {len(test_data):,} test")
    
    # 5. Save train.txt and test.txt
    print(f"\\n💾 Saving interaction files...")
    
    # KGAT format: user_idx item_idx (space-separated)
    train_interactions = train_data[['user_idx', 'movie_idx']].values
    test_interactions = test_data[['user_idx', 'movie_idx']].values
    
    # Save train.txt
    with open(os.path.join(output_dir, 'train.txt'), 'w') as f:
        for user_idx, movie_idx in train_interactions:
            f.write(f"{user_idx} {movie_idx}\\n")
    
    # Save test.txt  
    with open(os.path.join(output_dir, 'test.txt'), 'w') as f:
        for user_idx, movie_idx in test_interactions:
            f.write(f"{user_idx} {movie_idx}\\n")
    
    print(f"✅ Saved train.txt and test.txt")
    
    # 6. Create Knowledge Graph
    print(f"\\n🕸️  Creating knowledge graph...")
    
    # Parse movie genres
    all_genres = set()
    movie_genres = {}
    
    for _, row in movies_df.iterrows():
        movie_id = row['movie_id']
        if movie_id in movie_mapping:  # Only include movies in our dataset
            genres = row['genres'].split('|')
            movie_genres[movie_id] = genres
            all_genres.update(genres)
    
    all_genres = sorted(all_genres)
    print(f"✅ Found {len(all_genres)} unique genres")
    
    # Extract years from movie titles
    years = set()
    movie_years = {}
    
    for _, row in movies_df.iterrows():
        movie_id = row['movie_id']
        if movie_id in movie_mapping:
            title = row['title']
            # Extract year using regex (YYYY)
            year_match = re.search(r'\((\d{4})\)', title)
            if year_match:
                year = year_match.group(1)
                movie_years[movie_id] = year
                years.add(year)
    
    years = sorted(years)
    print(f"✅ Extracted {len(years)} unique years")
    
    # Create entity mappings (movies are items 0 to n_movies-1)
    n_movies = len(movie_mapping)
    entity_counter = n_movies
    
    # Genre entities
    genre_mapping = {}
    for genre in all_genres:
        genre_mapping[genre] = entity_counter
        entity_counter += 1
    
    # Year entities  
    year_mapping = {}
    for year in years:
        year_mapping[year] = entity_counter
        entity_counter += 1
    
    print(f"✅ Created entity mappings: {n_movies} movies + {len(genre_mapping)} genres + {len(year_mapping)} years = {entity_counter} total entities")
    
    # 7. Generate KG triples
    print(f"\\n📝 Generating KG triples...")
    
    kg_triples = []
    relations = {}
    relation_counter = 0
    
    # Movie-Genre relations
    if 'movie_genre' not in relations:
        relations['movie_genre'] = relation_counter
        relation_counter += 1
    
    movie_genre_relation = relations['movie_genre']
    
    for movie_id, genres in movie_genres.items():
        movie_idx = movie_mapping[movie_id]
        for genre in genres:
            genre_entity = genre_mapping[genre]
            kg_triples.append((movie_idx, movie_genre_relation, genre_entity))
    
    # Movie-Year relations
    if 'movie_year' not in relations:
        relations['movie_year'] = relation_counter
        relation_counter += 1
    
    movie_year_relation = relations['movie_year']
    
    for movie_id, year in movie_years.items():
        movie_idx = movie_mapping[movie_id]
        year_entity = year_mapping[year]
        kg_triples.append((movie_idx, movie_year_relation, year_entity))
    
    print(f"✅ Generated {len(kg_triples):,} KG triples with {len(relations)} relation types")
    
    # 8. Save KG file
    print(f"\\n💾 Saving knowledge graph...")
    
    with open(os.path.join(output_dir, 'kg_final.txt'), 'w') as f:
        for head, relation, tail in kg_triples:
            f.write(f"{head} {relation} {tail}\\n")
    
    print(f"✅ Saved kg_final.txt")
    
    # 9. Save mapping files
    print(f"\\n🗂️  Saving mapping files...")
    
    # user_list.txt: org_id remapped_id
    with open(os.path.join(output_dir, 'user_list.txt'), 'w') as f:
        f.write("org_id remapped_id\\n")
        for idx in range(len(user_mapping)):
            org_id = user_id_mapping[idx]
            f.write(f"{org_id} {idx}\\n")
    
    # item_list.txt: org_id remapped_id  
    with open(os.path.join(output_dir, 'item_list.txt'), 'w') as f:
        f.write("org_id remapped_id\\n")
        for idx in range(len(movie_mapping)):
            org_id = movie_id_mapping[idx]
            f.write(f"{org_id} {idx}\\n")
    
    # entity_list.txt: org_id remapped_id type
    with open(os.path.join(output_dir, 'entity_list.txt'), 'w') as f:
        f.write("org_id remapped_id type\\n")
        
        # Movies (items are also entities)
        for idx in range(len(movie_mapping)):
            org_id = movie_id_mapping[idx]  
            f.write(f"{org_id} {idx} movie\\n")
        
        # Genres
        for genre, entity_id in genre_mapping.items():
            f.write(f"{genre} {entity_id} genre\\n")
            
        # Years
        for year, entity_id in year_mapping.items():
            f.write(f"{year} {entity_id} year\\n")
    
    # relation_list.txt: org_id remapped_id
    with open(os.path.join(output_dir, 'relation_list.txt'), 'w') as f:
        f.write("org_id remapped_id\\n")
        for relation_name, relation_id in relations.items():
            f.write(f"{relation_name} {relation_id}\\n")
    
    print(f"✅ Saved mapping files")
    
    # 10. Generate statistics
    print(f"\\n📊 DATASET STATISTICS")
    print("="*60)
    print(f"Users: {len(user_mapping):,}")
    print(f"Movies: {len(movie_mapping):,}")
    print(f"Interactions: {len(positive_ratings):,}")
    print(f"Train interactions: {len(train_data):,}")
    print(f"Test interactions: {len(test_data):,}")
    print(f"Sparsity: {len(positive_ratings)/(len(user_mapping)*len(movie_mapping))*100:.4f}%")
    print(f"\\nKnowledge Graph:")
    print(f"Entities: {entity_counter:,}")
    print(f"- Movies: {n_movies:,}")
    print(f"- Genres: {len(genre_mapping):,}")
    print(f"- Years: {len(year_mapping):,}")
    print(f"Relations: {len(relations):,}")
    print(f"Triples: {len(kg_triples):,}")
    
    print(f"\\n🎉 Conversion complete! Files saved to: {output_dir}")
    return True

if __name__ == "__main__":
    input_dir = "external_datasets/movielens-1m/ml-1m"
    output_dir = "datasets/movielens-1m"
    
    success = parse_movielens_data(input_dir, output_dir)
    
    if success:
        print(f"\\n✅ MovieLens 1M successfully converted to KGAT format!")
        print(f"📁 Use --data_name movielens-1m when running KGAT scripts")
    else:
        print(f"❌ Conversion failed!")
