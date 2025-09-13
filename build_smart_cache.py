#!/usr/bin/env python
"""
Smart Title Cache Builder
Builds a targeted title cache focusing on the most frequently recommended items
"""

import os
import sys
import json
import time
import urllib.request
from collections import Counter
import random

def get_book_title_from_isbn(isbn):
    """Try to get book title from ISBN using Google Books API"""
    try:
        clean_isbn = ''.join(c for c in isbn if c.isdigit() or c.upper() == 'X')
        url = f"https://www.googleapis.com/books/v1/volumes?q=isbn:{clean_isbn}"
        
        with urllib.request.urlopen(url, timeout=5) as response:
            data = json.loads(response.read().decode())
        
        if 'items' in data and len(data['items']) > 0:
            book = data['items'][0]
            if 'volumeInfo' in book and 'title' in book['volumeInfo']:
                title = book['volumeInfo']['title']
                authors = book['volumeInfo'].get('authors', [])
                if authors:
                    return f"{title} by {', '.join(authors[:2])}"
                return title
        return None
    except Exception as e:
        print(f"  Error fetching {isbn}: {e}")
        return None

def find_popular_items(data_name, max_items=500):
    """Find the most popular items that are likely to be recommended"""
    print(f"🔍 Analyzing popular items in {data_name}...")
    
    # Load training data to find popular items
    train_file = os.path.join('datasets', data_name, 'train.txt')
    item_counts = Counter()
    
    if os.path.exists(train_file):
        with open(train_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    item_id = int(parts[1])
                    item_counts[item_id] += 1
    
    # Get most popular items
    popular_items = [item_id for item_id, count in item_counts.most_common(max_items)]
    print(f"📈 Found {len(popular_items)} popular items")
    return popular_items

def load_item_mapping(data_name):
    """Load item ID to ISBN mapping"""
    item_file = os.path.join('datasets', data_name, 'item_list.txt')
    mapping = {}
    
    with open(item_file, 'r') as f:
        next(f)  # Skip header
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                isbn = parts[0]
                item_id = int(parts[1])
                mapping[item_id] = isbn
    
    return mapping

def build_smart_cache(data_name, max_items=500):
    """Build a smart cache focusing on popular items"""
    print(f"🎯 Building smart title cache for {data_name}")
    print("="*60)
    
    # Load existing cache
    cache_file = os.path.join('datasets', data_name, 'title_cache.json')
    title_cache = {}
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                title_cache = json.load(f)
            print(f"📁 Loaded {len(title_cache)} existing titles")
        except:
            print("📁 Starting with empty cache")
    
    # Find popular items
    popular_items = find_popular_items(data_name, max_items)
    
    # Load item mapping
    item_mapping = load_item_mapping(data_name)
    
    # Get ISBNs for popular items
    target_isbns = []
    for item_id in popular_items:
        if item_id in item_mapping:
            isbn = item_mapping[item_id]
            if isbn not in title_cache:
                target_isbns.append(isbn)
    
    print(f"🎯 Need to fetch {len(target_isbns)} popular item titles")
    
    if not target_isbns:
        print("✅ All popular items already cached!")
        return True
    
    # Shuffle to avoid patterns
    random.shuffle(target_isbns)
    
    # Fetch titles for popular items
    fetched = 0
    failed = 0
    
    print(f"🌐 Fetching titles for popular items...")
    for i, isbn in enumerate(target_isbns[:max_items]):  # Limit to max_items
        print(f"📚 [{i+1}/{min(len(target_isbns), max_items)}] Fetching: {isbn}")
        
        title = get_book_title_from_isbn(isbn)
        if title:
            title_cache[isbn] = title
            print(f"  ✅ {title}")
            fetched += 1
        else:
            title_cache[isbn] = f"ISBN: {isbn}"
            print(f"  ❌ Fallback: ISBN: {isbn}")
            failed += 1
        
        # Save progress every 10 items
        if (i + 1) % 10 == 0:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(title_cache, f, indent=2, ensure_ascii=False)
            print(f"💾 Saved progress ({i+1} items processed)")
        
        # Respectful delay
        time.sleep(0.5)
    
    # Final save
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(title_cache, f, indent=2, ensure_ascii=False)
    
    print(f"\n🎉 Smart cache building complete!")
    print(f"📊 Statistics:")
    print(f"  • Total cached items: {len(title_cache)}")
    print(f"  • Successfully fetched: {fetched}")
    print(f"  • Failed/Fallback: {failed}")
    print(f"  • Cache coverage for popular items: {(fetched+failed)/len(target_isbns)*100:.1f}%")
    
    return True

if __name__ == '__main__':
    build_smart_cache('amazon-book', max_items=200)  # Build cache for 200 most popular items
