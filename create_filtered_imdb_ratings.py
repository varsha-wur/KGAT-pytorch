#!/usr/bin/env python3
"""
Create Filtered IMDb Ratings File
=================================

This script creates a clean version of the IMDb ratings file by removing
all movies with UNKNOWN ratings, keeping only movies with valid MPAA ratings.
"""

def create_filtered_imdb_ratings():
    """Create a filtered version of IMDb ratings without UNKNOWN entries."""
    
    input_file = "datasets/movielens-1m/movie_ratings_imdb.txt"
    output_file = "datasets/movielens-1m/movie_ratings_imdb_filtered.txt"
    
    print("🔍 Creating filtered IMDb ratings file...")
    print(f"   Input:  {input_file}")
    print(f"   Output: {output_file}")
    
    valid_ratings = []
    unknown_count = 0
    total_count = 0
    
    # Read and filter the ratings
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            total_count += 1
            
            if line and '\t' in line:
                parts = line.split('\t')
                if len(parts) >= 2:
                    movie_id = parts[0]
                    rating = parts[1].strip()
                    
                    # Only keep movies with valid ratings (not UNKNOWN)
                    if rating and rating not in ['UNKNOWN', 'NR', 'Not Found', 'Not Rated', '']:
                        valid_ratings.append(line)
                    else:
                        unknown_count += 1
    
    # Write the filtered ratings
    with open(output_file, 'w', encoding='utf-8') as f:
        for rating_line in valid_ratings:
            f.write(rating_line + '\n')
    
    print(f"📊 Filtering Results:")
    print(f"   Total movies processed: {total_count}")
    print(f"   Movies with UNKNOWN ratings: {unknown_count}")
    print(f"   Movies with valid ratings: {len(valid_ratings)}")
    print(f"   Filtered out: {unknown_count} movies ({unknown_count/total_count*100:.1f}%)")
    
    print(f"✅ Created filtered file: {output_file}")
    
    # Show rating distribution
    print(f"\n📈 Rating Distribution in Filtered File:")
    rating_counts = {}
    for line in valid_ratings:
        if '\t' in line:
            rating = line.split('\t')[1].strip()
            rating_counts[rating] = rating_counts.get(rating, 0) + 1
    
    for rating, count in sorted(rating_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   {rating}: {count} movies")
    
    return output_file

if __name__ == "__main__":
    create_filtered_imdb_ratings()
