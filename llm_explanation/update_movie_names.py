"""
Script: update_movie_names.py
Description: Updates entity_list.txt to replace generic movie names (movie_X) with actual movie titles from movies.dat
"""
import os

# Paths
MODIFIED_DATASET = r"c:\Users\kalid001\Documents\KGAT-pytorch\datasets\modified_dataset"
MOVIES_DAT = os.path.join(MODIFIED_DATASET, "movies.dat")
ENTITY_LIST = os.path.join(MODIFIED_DATASET, "kg", "entity_list.txt")
ENTITY_LIST_BACKUP = os.path.join(MODIFIED_DATASET, "kg", "entity_list_backup.txt")

def load_movie_titles():
    """Load movie titles from movies.dat"""
    movie_titles = {}
    
    print(f"Loading movie titles from: {MOVIES_DAT}")
    # Try different encodings
    for encoding in ['latin-1', 'cp1252', 'utf-8']:
        try:
            with open(MOVIES_DAT, 'r', encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        parts = line.split('::')
                        if len(parts) >= 2:
                            movie_id = parts[0]
                            title = parts[1]
                            movie_titles[movie_id] = title
            print(f"Successfully loaded with {encoding} encoding")
            break
        except UnicodeDecodeError:
            print(f"Failed with {encoding} encoding, trying next...")
            movie_titles = {}  # Reset on failure
    
    print(f"Loaded {len(movie_titles)} movie titles")
    return movie_titles

def update_entity_list():
    """Update entity_list.txt with actual movie names"""
    
    # Load movie titles
    movie_titles = load_movie_titles()
    
    # Create backup
    print(f"Creating backup: {ENTITY_LIST_BACKUP}")
    os.system(f'copy "{ENTITY_LIST}" "{ENTITY_LIST_BACKUP}"')
    
    # Read current entity list
    print(f"Reading entity list: {ENTITY_LIST}")
    updated_lines = []
    movies_updated = 0
    
    with open(ENTITY_LIST, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 3:
                    entity_id = parts[0]
                    entity_type = parts[1]
                    current_name = parts[2]
                    
                    # If it's a movie entity, try to update with real movie name
                    if entity_type == 'movie':
                        # Extract movie ID from entity_id (assuming entity_id corresponds to movie_id)
                        movie_id = entity_id
                        if movie_id in movie_titles:
                            real_title = movie_titles[movie_id]
                            updated_line = f"{entity_id}\t{entity_type}\t{real_title}"
                            updated_lines.append(updated_line)
                            movies_updated += 1
                            print(f"Updated movie {movie_id}: {current_name} -> {real_title}")
                        else:
                            # Keep original if no match found
                            updated_lines.append(line)
                    else:
                        # Keep non-movie entities as they are
                        updated_lines.append(line)
                else:
                    updated_lines.append(line)
            else:
                updated_lines.append(line)
    
    # Write updated entity list
    print(f"Writing updated entity list: {ENTITY_LIST}")
    with open(ENTITY_LIST, 'w', encoding='utf-8') as f:
        for line in updated_lines:
            f.write(line + '\n')
    
    print(f"Successfully updated {movies_updated} movie entities with real titles!")

def test_update():
    """Test the update by showing some examples"""
    print("\n=== Testing Updated Entity List ===")
    
    # Show first few movie entities
    with open(ENTITY_LIST, 'r', encoding='utf-8') as f:
        movie_count = 0
        for line in f:
            line = line.strip()
            if line:
                parts = line.split('\t')
                if len(parts) >= 3 and parts[1] == 'movie':
                    print(f"{parts[0]} -> {parts[2]}")
                    movie_count += 1
                    if movie_count >= 10:  # Show first 10 movies
                        break

if __name__ == "__main__":
    print("Updating entity_list.txt with actual movie names...")
    update_entity_list()
    test_update()
    print("Done!")
