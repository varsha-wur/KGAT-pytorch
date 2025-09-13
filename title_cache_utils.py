#!/usr/bin/env python
"""
Title Cache Utilities
Functions for loading and using the pre-built book title cache
"""

import os
import json

def load_title_cache(data_name):
    """Load the title cache for a dataset"""
    cache_file = os.path.join('datasets', data_name, 'title_cache.json')
    
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️  Warning: Could not load title cache: {e}")
    
    return {}

def get_item_title(item_id, item_mapping, title_cache):
    """Get the formatted title for an item ID"""
    if item_id in item_mapping:
        isbn = item_mapping[item_id]
        if isbn in title_cache:
            title = title_cache[isbn]
            # If it's not just the fallback ISBN format, show title + ID
            if not title.startswith("ISBN:"):
                return f"{title} (ID:{item_id})"
            else:
                return f"{title} (ID:{item_id})"
        else:
            return f"ISBN: {isbn} (ID:{item_id})"
    else:
        return f"Item_{item_id}"

def format_item_display_with_cache(item_id, item_mapping, title_cache, max_length=50):
    """Format item display with title, truncating if too long"""
    full_title = get_item_title(item_id, item_mapping, title_cache)
    
    if len(full_title) > max_length:
        # Find a good place to truncate (prefer after title before ISBN/ID)
        if " (ID:" in full_title:
            title_part = full_title.split(" (ID:")[0]
            id_part = " (ID:" + full_title.split(" (ID:")[1]
            
            if len(title_part) > max_length - len(id_part) - 3:
                truncated_title = title_part[:max_length - len(id_part) - 3] + "..."
                return truncated_title + id_part
        
        # Simple truncation as fallback
        return full_title[:max_length-3] + "..."
    
    return full_title

def get_multiple_item_titles(item_ids, item_mapping, title_cache):
    """Get titles for multiple items efficiently"""
    return [get_item_title(item_id, item_mapping, title_cache) for item_id in item_ids]

def print_cache_stats(data_name):
    """Print statistics about the title cache"""
    title_cache = load_title_cache(data_name)
    
    if not title_cache:
        print(f"❌ No title cache found for {data_name}")
        return False
    
    # Count actual titles vs fallback ISBNs
    real_titles = sum(1 for title in title_cache.values() if not title.startswith("ISBN:"))
    fallback_titles = len(title_cache) - real_titles
    
    print(f"📚 Title Cache Stats for {data_name}:")
    print(f"  • Total cached items: {len(title_cache)}")
    print(f"  • Real titles: {real_titles}")
    print(f"  • Fallback ISBNs: {fallback_titles}")
    print(f"  • Success rate: {real_titles/len(title_cache)*100:.1f}%")
    
    return True

if __name__ == '__main__':
    # Demo usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Title cache utilities demo")
    parser.add_argument('--data_name', type=str, default='amazon-book',
                       help='Dataset name')
    args = parser.parse_args()
    
    print_cache_stats(args.data_name)
