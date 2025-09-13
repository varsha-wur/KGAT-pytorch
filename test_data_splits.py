#!/usr/bin/env python3
"""
Verify the data splits and user overlap between train/validation/test
"""

import os

def test_data_splits():
    print("🔍 TESTING DATA SPLITS")
    print("=" * 40)
    
    base_dir = "datasets/modified_dataset"
    train_file = f"{base_dir}/train.txt"
    valid_file = f"{base_dir}/valid.txt"
    test_file = f"{base_dir}/test.txt"
    
    # Load users from each file
    def load_users_from_file(filename):
        users = set()
        interactions = 0
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        user_id = int(parts[0])
                        items = parts[1:]
                        users.add(user_id)
                        interactions += len(items)
        return users, interactions
    
    print("📊 Loading data from files...")
    train_users, train_interactions = load_users_from_file(train_file)
    valid_users, valid_interactions = load_users_from_file(valid_file)
    test_users, test_interactions = load_users_from_file(test_file)
    
    print(f"   📁 Train: {len(train_users):,} users, {train_interactions:,} interactions")
    print(f"   📁 Valid: {len(valid_users):,} users, {valid_interactions:,} interactions")
    print(f"   📁 Test:  {len(test_users):,} users, {test_interactions:,} interactions")
    
    # Check overlaps
    print("\n🔄 Checking user overlaps...")
    train_valid_overlap = train_users & valid_users
    train_test_overlap = train_users & test_users
    valid_test_overlap = valid_users & test_users
    
    print(f"   🔄 Train ∩ Valid: {len(train_valid_overlap):,} users")
    print(f"   🔄 Train ∩ Test:  {len(train_test_overlap):,} users") 
    print(f"   🔄 Valid ∩ Test:  {len(valid_test_overlap):,} users")
    
    # All users
    all_users = train_users | valid_users | test_users
    print(f"   👥 Total unique users: {len(all_users):,}")
    
    # Validate expected structure
    print("\n✅ VALIDATION CHECKS:")
    
    # Check 1: Most users should be in all three sets (our split strategy)
    expected_overlap = len(valid_users)  # Should be close to validation users
    if len(train_valid_overlap) >= expected_overlap * 0.9:
        print(f"   ✅ User overlap correct: {len(train_valid_overlap):,}/{len(valid_users):,} users in train & valid")
    else:
        print(f"   ❌ User overlap issue: {len(train_valid_overlap):,}/{len(valid_users):,} users in train & valid")
    
    # Check 2: Validation should have ~1 interaction per user
    if valid_interactions == len(valid_users):
        print(f"   ✅ Validation interactions correct: 1 per user ({valid_interactions:,})")
    else:
        print(f"   ⚠️  Validation interactions: {valid_interactions/len(valid_users):.1f} per user")
    
    # Check 3: Test should have ~1 interaction per user  
    if test_interactions == len(test_users):
        print(f"   ✅ Test interactions correct: 1 per user ({test_interactions:,})")
    else:
        print(f"   ⚠️  Test interactions: {test_interactions/len(test_users):.1f} per user")
    
    # Check 4: Training should have the bulk of interactions
    total_interactions = train_interactions + valid_interactions + test_interactions
    train_ratio = train_interactions / total_interactions
    if train_ratio > 0.85:
        print(f"   ✅ Training ratio correct: {train_ratio:.1%} of all interactions")
    else:
        print(f"   ⚠️  Training ratio: {train_ratio:.1%} of all interactions")
    
    # Check 5: Data files exist and are non-empty
    files_ok = all(os.path.exists(f) and os.path.getsize(f) > 0 for f in [train_file, valid_file, test_file])
    if files_ok:
        print(f"   ✅ All data files exist and are non-empty")
    else:
        print(f"   ❌ Some data files missing or empty")
    
    print(f"\n📈 SUMMARY STATISTICS:")
    print(f"   📊 Total interactions: {total_interactions:,}")
    print(f"   📊 Train/Valid/Test: {train_interactions:,}/{valid_interactions:,}/{test_interactions:,}")
    print(f"   📊 Ratio: {train_interactions/(valid_interactions+test_interactions):.1f}/1.0/1.0")
    
    return files_ok and len(train_valid_overlap) > 0

if __name__ == "__main__":
    success = test_data_splits()
    if success:
        print("\n🎉 Data splits are correctly structured!")
    else:
        print("\n💥 Data splits have issues!")
