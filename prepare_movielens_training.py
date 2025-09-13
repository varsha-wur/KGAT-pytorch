#!/usr/bin/env python3
"""
Prepare MovieLens data for KGAT training
Creates train.txt and test.txt from ratings.dat
"""

import pandas as pd
import numpy as np
from collections import defaultdict
import os

def main():
    print("📊 PREPARING MOVIELENS DATA FOR KGAT TRAINING")
    print("=" * 60)
    
    base_dir = "datasets/modified_dataset"
    ratings_file = f"{base_dir}/ratings.dat"
    train_file = f"{base_dir}/train.txt"
    test_file = f"{base_dir}/test.txt"
    valid_file = f"{base_dir}/valid.txt"  # Add validation file
    
    # Load ratings data
    print("📖 Loading ratings data...")
    ratings = []
    with open(ratings_file, 'r', encoding='latin-1') as f:
        for line in f:
            parts = line.strip().split('::')
            if len(parts) >= 4:
                user_id = int(parts[0])
                movie_id = int(parts[1])
                rating = float(parts[2])
                timestamp = int(parts[3])
                ratings.append((user_id, movie_id, rating, timestamp))
    
    print(f"   ✅ Loaded {len(ratings):,} ratings")
    
    # Convert to DataFrame for easier processing
    df = pd.DataFrame(ratings, columns=['user_id', 'movie_id', 'rating', 'timestamp'])
    
    # Ensure IDs are integers
    df['user_id'] = df['user_id'].astype(int)
    df['movie_id'] = df['movie_id'].astype(int)
    
    # Filter ratings >= 4.0 (positive interactions)
    df_positive = df[df['rating'] >= 4.0].copy()
    print(f"   ✅ Filtered to {len(df_positive):,} positive ratings (>= 4.0)")
    
    # Sort by timestamp for chronological split
    df_positive = df_positive.sort_values('timestamp')
    
    # Group by user and create train/validation/test split
    print("📊 Creating train/validation/test split...")
    user_interactions = defaultdict(list)
    
    for _, row in df_positive.iterrows():
        user_interactions[int(row['user_id'])].append(int(row['movie_id']))
    
    # Simple split: 1 for test, 1 for validation, rest for training
    train_data = {}
    valid_data = {}
    test_data = {}
    
    for user_id, movies in user_interactions.items():
        if len(movies) >= 3:  # Need at least 3 interactions (1 train, 1 valid, 1 test)
            # Last interaction for test
            # Second-to-last for validation
            # Everything else for training
            train_data[user_id] = movies[:-2]
            valid_data[user_id] = movies[-2:-1]  # Single item list
            test_data[user_id] = movies[-1:]     # Single item list
            
        elif len(movies) == 2:  # Users with exactly 2 interactions
            # 1 for train, 1 for validation (skip test for these users)
            train_data[user_id] = movies[:1]
            valid_data[user_id] = movies[1:]
            # No test data for these users
    
    print(f"   ✅ Train users: {len(train_data):,}")
    print(f"   ✅ Validation users: {len(valid_data):,}")
    print(f"   ✅ Test users: {len(test_data):,}")
    
    # Write train.txt
    print("💾 Writing train.txt...")
    with open(train_file, 'w') as f:
        for user_id, movies in train_data.items():
            if movies:  # Only write if user has training interactions
                f.write(f"{user_id} " + " ".join(map(str, movies)) + "\n")
    
    # Write valid.txt
    print("💾 Writing valid.txt...")
    with open(valid_file, 'w') as f:
        for user_id, movies in valid_data.items():
            if movies:  # Only write if user has validation interactions
                f.write(f"{user_id} " + " ".join(map(str, movies)) + "\n")
    
    # Write test.txt
    print("💾 Writing test.txt...")
    with open(test_file, 'w') as f:
        for user_id, movies in test_data.items():
            if movies:  # Only write if user has test interactions
                f.write(f"{user_id} " + " ".join(map(str, movies)) + "\n")
    
    # Statistics
    train_interactions = sum(len(movies) for movies in train_data.values())
    valid_interactions = sum(len(movies) for movies in valid_data.values())
    test_interactions = sum(len(movies) for movies in test_data.values())
    
    print(f"\n📈 DATASET STATISTICS:")
    print(f"   Total users: {len(user_interactions):,}")
    print(f"   Train interactions: {train_interactions:,}")
    print(f"   Validation interactions: {valid_interactions:,}")
    print(f"   Test interactions: {test_interactions:,}")
    print(f"   Train/Valid/Test ratio: {train_interactions/(valid_interactions+test_interactions):.2f}/1.0/1.0")
    
    print(f"\n✅ TRAINING DATA READY!")
    print(f"   📁 {train_file}")
    print(f"   📁 {valid_file}")
    print(f"   📁 {test_file}")

if __name__ == "__main__":
    main()
