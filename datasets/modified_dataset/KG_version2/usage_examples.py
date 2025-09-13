#!/usr/bin/env python3
"""
Usage Examples for Movie Info Extractor
=======================================

This script demonstrates how to use the extract_movie_info.py script
and provides some example movie IDs to try.
"""

import subprocess
import sys

def run_extractor(movie_id):
    """Run the movie info extractor for a given movie ID"""
    print(f"\n{'='*80}")
    print(f"EXTRACTING INFO FOR MOVIE ID: {movie_id}")
    print(f"{'='*80}")
    
    try:
        result = subprocess.run([sys.executable, 'extract_movie_info.py', str(movie_id)], 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
    except Exception as e:
        print(f"Error running extractor: {e}")

def main():
    print("Movie Info Extractor - Usage Examples")
    print("====================================")
    
    # Some interesting movie IDs to try
    example_movies = [
        1,    # Toy Story (G-rated animation)
        10,   # GoldenEye (PG-13 action)
        25,   # Example movie
        50,   # Example movie
        100   # Example movie
    ]
    
    print(f"\nTesting with example movie IDs: {example_movies}")
    print("\nCommands you can run manually:")
    for movie_id in example_movies:
        print(f"  python extract_movie_info.py {movie_id}")
    
    # Ask user which movie to extract
    while True:
        try:
            user_input = input(f"\nEnter a movie ID to extract (1-3343) or 'q' to quit: ").strip()
            
            if user_input.lower() == 'q':
                break
            
            movie_id = int(user_input)
            if 1 <= movie_id <= 3343:
                run_extractor(movie_id)
            else:
                print("Please enter a movie ID between 1 and 3343")
                
        except ValueError:
            print("Please enter a valid number or 'q' to quit")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break

if __name__ == "__main__":
    main()
