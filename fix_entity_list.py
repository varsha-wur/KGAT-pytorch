#!/usr/bin/env python3
"""
Fix the corrupted entity_list.txt file by extracting and reformatting the data.
"""

import re
from pathlib import Path

def fix_entity_list():
    """Fix the corrupted entity list file."""
    
    # Read the corrupted file
    original_file = Path("datasets/movielens-1m/entity_list.txt")
    fixed_file = Path("datasets/movielens-1m/entity_list_fixed.txt")
    
    print("🔧 Fixing corrupted entity_list.txt...")
    
    with open(original_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by \n literals and clean up
    lines = content.replace('\\n', '\n').split('\n')
    
    # Filter out empty lines and process each line
    valid_lines = []
    for line in lines:
        line = line.strip()
        if line and not line.startswith('['):  # Skip empty lines and any formatting artifacts
            # Split by tab or space (handle both formats)
            parts = re.split(r'\s+', line, 2)  # Split into max 3 parts
            if len(parts) >= 2:
                valid_lines.append('\t'.join(parts))
    
    # Write the fixed file
    with open(fixed_file, 'w', encoding='utf-8') as f:
        for line in valid_lines:
            f.write(f"{line}\n")
    
    print(f"   ✅ Fixed entity list: {len(valid_lines)} entities")
    print(f"   📄 Saved to: {fixed_file}")
    
    # Now replace the original file
    original_file.unlink()  # Delete original
    fixed_file.rename(original_file)  # Rename fixed to original
    
    print(f"   ✅ Replaced original file")
    
    # Print sample of fixed content
    print(f"\n📋 Sample content:")
    with open(original_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 10:
                print(f"   {line.strip()}")
            else:
                break

if __name__ == "__main__":
    fix_entity_list()
