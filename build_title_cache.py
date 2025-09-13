#!/usr/bin/env python
"""
Book Title Cache Builder
Fetches book titles for all ISBNs in the dataset and stores them locally
to avoid repeated API calls during analysis
"""

import os
import sys
import json
import time
import urllib.request
from tqdm import tqdm
import argparse

def get_book_title_from_isbn(isbn):
    """Try to get book title from ISBN using Google Books API"""
    try:
        # Clean ISBN (remove hyphens, spaces)
        clean_isbn = ''.join(c for c in isbn if c.isdigit() or c.upper() == 'X')
        
        # Google Books API URL
        url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{clean_isbn}"
        
        # Make request with timeout
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode())
        
        if 'items' in data and len(data['items']) > 0:
            book = data['items'][0]
            if 'volumeInfo' in book and 'title' in book['volumeInfo']:
                title = book['volumeInfo']['title']
                # Get author if available
                authors = book['volumeInfo'].get('authors', [])
                if authors:
                    return f"{title} by {', '.join(authors[:2])}"  # Max 2 authors
                return title
        
        return None
    except Exception as e:
        print(f"  Error fetching {isbn}: {e}")
        return None

def load_existing_cache(cache_file):
    """Load existing title cache if it exists"""
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Warning: Could not load existing cache: {e}")
    return {}

def save_cache(cache, cache_file):
    """Save title cache to file"""
    try:
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        print(f"❌ Error saving cache: {e}")
        return False

def build_title_cache(data_name, batch_size=50, delay=1.0):
    """Build complete title cache for a dataset"""
    print(f"🔨 Building title cache for dataset: {data_name}")
    print("="*60)
    
    # Load item list
    item_file = os.path.join('datasets', data_name, 'item_list.txt')
    if not os.path.exists(item_file):
        print(f"❌ Item list file not found: {item_file}")
        return False
    
    # Cache file path
    cache_file = os.path.join('datasets', data_name, 'title_cache.json')
    
    # Load existing cache
    print("📁 Loading existing cache...")
    title_cache = load_existing_cache(cache_file)
    print(f"✅ Loaded {len(title_cache)} existing titles")
    
    # Read all ISBNs
    print("📖 Reading item list...")
    isbns = []
    isbn_to_id = {}
    
    with open(item_file, 'r') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split()  # Use split() instead of split('\t')
            if len(parts) >= 2:
                isbn = parts[0]
                item_id = int(parts[1])
                isbns.append(isbn)
                isbn_to_id[isbn] = item_id
    
    print(f"📚 Found {len(isbns)} items in dataset")
    
    # Filter ISBNs that don't have titles yet
    missing_isbns = [isbn for isbn in isbns if isbn not in title_cache]
    print(f"🔍 Need to fetch {len(missing_isbns)} missing titles")
    
    if not missing_isbns:
        print("🎉 All titles already cached!")
        return True
    
    # Fetch missing titles in batches
    print(f"\n🌐 Fetching missing titles (batch size: {batch_size}, delay: {delay}s)...")
    print("⏰ This may take a while depending on the number of items...")
    
    failed_count = 0
    success_count = 0
    
    with tqdm(total=len(missing_isbns), desc="Fetching titles") as pbar:
        for i, isbn in enumerate(missing_isbns):
            # Fetch title
            title = get_book_title_from_isbn(isbn)
            
            if title:
                title_cache[isbn] = title
                success_count += 1
                pbar.set_postfix({"Success": success_count, "Failed": failed_count})
            else:
                # Store as failed to avoid retrying
                title_cache[isbn] = f"ISBN: {isbn}"  # Fallback format
                failed_count += 1
                pbar.set_postfix({"Success": success_count, "Failed": failed_count})
            
            pbar.update(1)
            
            # Save progress every batch_size items
            if (i + 1) % batch_size == 0:
                if save_cache(title_cache, cache_file):
                    pbar.set_description(f"Saved progress ({i+1}/{len(missing_isbns)})")
                
                # Delay to be respectful to API
                time.sleep(delay)
    
    # Final save
    print(f"\n💾 Saving final cache...")
    if save_cache(title_cache, cache_file):
        print(f"✅ Successfully saved {len(title_cache)} titles to {cache_file}")
        print(f"📊 Statistics:")
        print(f"  • Total items: {len(isbns)}")
        print(f"  • Successfully fetched: {success_count}")
        print(f"  • Failed/Fallback: {failed_count}")
        print(f"  • Already cached: {len(isbns) - len(missing_isbns)}")
        return True
    else:
        print("❌ Failed to save cache")
        return False

def verify_cache(data_name):
    """Verify the integrity of the title cache"""
    print(f"🔍 Verifying title cache for {data_name}...")
    
    cache_file = os.path.join('datasets', data_name, 'title_cache.json')
    item_file = os.path.join('datasets', data_name, 'item_list.txt')
    
    if not os.path.exists(cache_file):
        print(f"❌ Cache file not found: {cache_file}")
        return False
    
    if not os.path.exists(item_file):
        print(f"❌ Item file not found: {item_file}")
        return False
    
    # Load cache
    title_cache = load_existing_cache(cache_file)
    
    # Load item list
    isbns = []
    with open(item_file, 'r') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split()  # Use split() instead of split('\t')
            if len(parts) >= 2:
                isbns.append(parts[0])
    
    # Check coverage
    cached_count = sum(1 for isbn in isbns if isbn in title_cache)
    coverage = cached_count / len(isbns) * 100 if isbns else 0
    
    print(f"📊 Cache Statistics:")
    print(f"  • Total items in dataset: {len(isbns)}")
    print(f"  • Items in cache: {cached_count}")
    print(f"  • Coverage: {coverage:.1f}%")
    
    # Show some examples
    print(f"\n📝 Sample entries:")
    sample_isbns = isbns[:5]
    for isbn in sample_isbns:
        title = title_cache.get(isbn, "Not cached")
        print(f"  • {isbn}: {title}")
    
    return coverage >= 95  # Consider 95%+ coverage as good

def main():
    parser = argparse.ArgumentParser(description="Build book title cache for KGAT dataset")
    parser.add_argument('--data_name', type=str, default='amazon-book',
                       help='Dataset name (default: amazon-book)')
    parser.add_argument('--batch_size', type=int, default=50,
                       help='Batch size for saving progress (default: 50)')
    parser.add_argument('--delay', type=float, default=1.0,
                       help='Delay between batches in seconds (default: 1.0)')
    parser.add_argument('--verify_only', action='store_true',
                       help='Only verify existing cache, do not build')
    
    args = parser.parse_args()
    
    if args.verify_only:
        success = verify_cache(args.data_name)
        if success:
            print("✅ Cache verification passed!")
        else:
            print("❌ Cache verification failed!")
    else:
        success = build_title_cache(args.data_name, args.batch_size, args.delay)
        if success:
            print("\n🎉 Title cache building completed successfully!")
            # Verify the built cache
            verify_cache(args.data_name)
        else:
            print("\n❌ Title cache building failed!")

if __name__ == '__main__':
    main()
