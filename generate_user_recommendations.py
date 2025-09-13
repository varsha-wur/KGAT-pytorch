#!/usr/bin/env python3
"""
Generate movie recommendations for 5 different types of users using trained KGAT model
- 3 users under 18
- 2 users 18 and older  
- All interaction levels included
- Top 150 recommendations per user
- Use existing users from test set
- Use best KGAT model (epoch 480)
"""

import os
import sys
import json
import pickle
import random
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import torch

# Add current directory to Python path
current_dir = os.getcwd()
sys.path.insert(0, current_dir)

# Import using absolute paths to avoid parser module conflict
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Load modules
parser_kgat = load_module_from_path("parser_kgat", os.path.join(current_dir, 'parser', 'parser_kgat.py'))
model_helper = load_module_from_path("model_helper", os.path.join(current_dir, 'utils', 'model_helper.py'))

from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT

# Use functions from loaded modules
parse_kgat_args = parser_kgat.parse_kgat_args
load_model = model_helper.load_model

def load_user_data(users_file):
    """Load user demographics from users.dat file"""
    users = {}
    with open(users_file, 'r') as f:
        for line in f:
            parts = line.strip().split('::')
            user_id = int(parts[0])
            gender = parts[1]
            age = int(parts[2])
            occupation = int(parts[3])
            zipcode = parts[4]
            users[user_id] = {
                'gender': gender,
                'age': age,
                'occupation': occupation,
                'zipcode': zipcode
            }
    return users

def load_movie_data(movies_file):
    """Load movie information from movies.dat file"""
    movies = {}
    with open(movies_file, 'r') as f:
        for line in f:
            parts = line.strip().split('::')
            movie_id = int(parts[0])
            title = parts[1]
            genres = parts[2].split('|')
            movies[movie_id] = {
                'title': title,
                'genres': genres
            }
    return movies

def load_test_users(test_file):
    """Load users from test set"""
    test_users = set()
    with open(test_file, 'r') as f:
        for line in f:
            user_id = int(line.strip().split()[0])
            test_users.add(user_id)
    return test_users

def count_user_interactions(train_file, validation_file, test_file):
    """Count interactions per user across all datasets"""
    user_counts = {}
    
    # Count from train file
    with open(train_file, 'r') as f:
        for line in f:
            user_id = int(line.strip().split()[0])
            user_counts[user_id] = user_counts.get(user_id, 0) + 1
    
    # Count from validation file (if it exists)
    if os.path.exists(validation_file):
        with open(validation_file, 'r') as f:
            for line in f:
                user_id = int(line.strip().split()[0])
                user_counts[user_id] = user_counts.get(user_id, 0) + 1
    else:
        print(f"   ⚠️  Validation file not found: {validation_file}")
    
    # Count from test file
    with open(test_file, 'r') as f:
        for line in f:
            user_id = int(line.strip().split()[0])
            user_counts[user_id] = user_counts.get(user_id, 0) + 1
    
    return user_counts

def select_target_users(users_data, test_users, user_counts):
    """
    Select 5 diverse users from test set:
    - 3 users under 18
    - 2 users 18 and older
    - No restrictions on activity level
    """
    
    # Categorize all test users by age
    young_users = []      # Under 18
    older_users = []      # 18 and older
    
    for user_id in test_users:
        if user_id not in users_data:
            continue
            
        user = users_data[user_id]
        age = user['age']
        interaction_count = user_counts.get(user_id, 0)
        
        user_info = {
            'user_id': user_id,
            'age': age,
            'interaction_count': interaction_count,
            'gender': user['gender'],
            'occupation': user['occupation'],
            'zipcode': user['zipcode']
        }
        
        if age < 18:
            young_users.append(user_info)
        else:
            older_users.append(user_info)
    
    # Sort by user_id for consistent selection
    young_users.sort(key=lambda x: x['user_id'])
    older_users.sort(key=lambda x: x['user_id'])
    
    # Select users
    selected_users = []
    user_profiles = []
    
    # Select 3 young users (under 18)
    for i in range(min(3, len(young_users))):
        user_info = young_users[i]
        selected_users.append(user_info['user_id'])
        
        profile = {
            'user_id': user_info['user_id'],
            'age': user_info['age'],
            'gender': user_info['gender'],
            'age_group': 'Teen',
            'activity_level': f"{user_info['interaction_count']} interactions",
            'interaction_count': user_info['interaction_count'],
            'occupation': user_info['occupation'],
            'zipcode': user_info['zipcode']
        }
        user_profiles.append(profile)
    
    # Select 2 older users (18+)
    for i in range(min(2, len(older_users))):
        user_info = older_users[i]
        selected_users.append(user_info['user_id'])
        
        # Determine age group
        age = user_info['age']
        if 18 <= age <= 30:
            age_group = 'Young Adult'
        elif 31 <= age <= 50:
            age_group = 'Adult'
        else:
            age_group = 'Senior'
        
        profile = {
            'user_id': user_info['user_id'],
            'age': user_info['age'],
            'gender': user_info['gender'],
            'age_group': age_group,
            'activity_level': f"{user_info['interaction_count']} interactions",
            'interaction_count': user_info['interaction_count'],
            'occupation': user_info['occupation'],
            'zipcode': user_info['zipcode']
        }
        user_profiles.append(profile)
    
    return selected_users, user_profiles

def generate_recommendations(model, dataloader, user_id, k=150, device='cpu'):
    """Generate top-k recommendations for a user"""
    model.eval()
    
    # Get user and item embeddings using KGAT's method
    with torch.no_grad():
        # Get all embeddings using KGAT's calc_cf_embeddings method
        all_embeddings = model.calc_cf_embeddings()  # (n_users + n_entities, concat_dim)
        
        # Split into user and item embeddings
        # Users are at the end: entities (0 to n_entities-1), users (n_entities to n_entities+n_users-1)
        n_entities = dataloader.n_entities
        n_items = dataloader.n_items
        
        # Get user embedding (user IDs start from n_entities)
        user_embedding = all_embeddings[user_id + n_entities].unsqueeze(0)  # [1, concat_dim]
        
        # Get item embeddings (items are entities 0 to n_items-1)
        item_embeddings = all_embeddings[:n_items]  # [n_items, concat_dim]
        
        # Calculate scores for all items
        scores = torch.matmul(user_embedding, item_embeddings.transpose(0, 1))  # [1, n_items]
        scores = scores.squeeze(0)  # [n_items]
        
        # Get top-k items
        _, top_items = torch.topk(scores, k=k)
        top_items = top_items.cpu().numpy()
        top_scores = scores[top_items].cpu().numpy()
    
    return top_items, top_scores

def save_recommendations(user_id, user_profile, recommendations, scores, movies_data, output_dir):
    """Save recommendations to file"""
    output_file = output_dir / f"candidate_recommendations_user{user_profile['user_id']}.txt"
    
    with open(output_file, 'w') as f:
        # Write header with user information
        f.write(f"# Movie Recommendations for User {user_id}\n")
        f.write(f"# User Profile:\n")
        f.write(f"#   Age: {user_profile['age']} ({user_profile['age_group']})\n")
        f.write(f"#   Gender: {user_profile['gender']}\n")
        f.write(f"#   Activity Level: {user_profile['activity_level']} ({user_profile['interaction_count']} interactions)\n")
        f.write(f"#   Occupation: {user_profile['occupation']}\n")
        f.write(f"#   Zip Code: {user_profile['zipcode']}\n")
        f.write(f"# \n")
        f.write(f"# Format: MovieID | Score | Title | Genres\n")
        f.write(f"# Total Recommendations: {len(recommendations)}\n")
        f.write(f"#" + "="*80 + "\n")
        
        # Write recommendations
        for i, (movie_id, score) in enumerate(zip(recommendations, scores)):
            movie_info = movies_data.get(movie_id, {'title': 'Unknown', 'genres': ['Unknown']})
            title = movie_info['title']
            genres = '|'.join(movie_info['genres'])
            
            f.write(f"{movie_id:4d} | {score:8.4f} | {title:<50} | {genres}\n")
    
    print(f"✅ Saved recommendations for User {user_id} to: {output_file}")
    return output_file

def save_user_ids(user_profiles, output_dir):
    """Save selected user IDs and profiles to a file for later use"""
    user_ids_file = output_dir / "selected_user_ids.json"
    
    # Create a summary for easy reference
    user_summary = {
        'selected_users': [profile['user_id'] for profile in user_profiles],
        'user_profiles': user_profiles,
        'selection_criteria': {
            'total_users': 5,
            'age_distribution': '3 users under 18, 2 users 18+',
            'activity_levels': 'All interaction counts included (no filtering)',
            'recommendations_per_user': 150,
            'model_used': 'KGAT best model (epoch 480)'
        }
    }
    
    with open(user_ids_file, 'w') as f:
        json.dump(user_summary, f, indent=2)
    
    print(f"💾 Saved user ID summary to: {user_ids_file}")
    return user_ids_file

def main():
    """Main function to generate recommendations"""
    print("🎬 KGAT MOVIE RECOMMENDATION GENERATOR")
    print("=" * 50)
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    
    # Paths
    data_dir = Path("datasets/modified_dataset")
    models_dir = Path("datasets/modified_dataset/trained_models")
    output_dir = models_dir / "recommendations"
    output_dir.mkdir(exist_ok=True)
    
    # Data files
    users_file = data_dir / "users.dat"
    movies_file = data_dir / "movies.dat"
    train_file = data_dir / "train.txt"
    validation_file = data_dir / "valid.txt"
    test_file = data_dir / "test.txt"
    
    print("📁 Loading data files...")
    
    # Load data
    users_data = load_user_data(users_file)
    movies_data = load_movie_data(movies_file)
    test_users = load_test_users(test_file)
    user_counts = count_user_interactions(train_file, validation_file, test_file)
    
    print(f"   ✅ Loaded {len(users_data)} users")
    print(f"   ✅ Loaded {len(movies_data)} movies")
    print(f"   ✅ Found {len(test_users)} test users")
    
    # Select target users
    print("\n👥 Selecting target users...")
    selected_users, user_profiles = select_target_users(users_data, test_users, user_counts)
    
    if len(selected_users) < 5:
        print(f"⚠️  Only found {len(selected_users)} users matching criteria")
        print("Available user profiles:")
        for profile in user_profiles:
            print(f"   User {profile['user_id']}: {profile['age']} years old, {profile['activity_level']}, {profile['interaction_count']} interactions")
    else:
        print(f"✅ Selected 5 users matching criteria:")
        for i, profile in enumerate(user_profiles, 1):
            print(f"   {i}. User {profile['user_id']}: {profile['age_group']} ({profile['age']}), {profile['activity_level']} ({profile['interaction_count']} interactions)")
    
    # Save user IDs for later use
    user_ids_file = save_user_ids(user_profiles, output_dir)
    
    # Load model and data loader
    print(f"\n🤖 Loading KGAT model...")
    
    # Parse arguments (use default values)
    args = parse_kgat_args()
    args.data_name = 'modified_dataset'
    args.data_dir = str(data_dir.parent)  # Point to datasets directory
    args.use_pretrain = 0  # Disable pretraining (no pretrained data for modified dataset)
    
    # Load data loader
    class SimpleLogger:
        def info(self, msg): print(f"   📊 {msg}")
        def warning(self, msg): print(f"   ⚠️  {msg}")
    
    data_loader = DataLoaderKGAT(args, logging=SimpleLogger())
    
    # Load best model (epoch 480)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   🖥️  Using device: {device}")
    
    # Initialize model
    model = KGAT(args, data_loader.n_users, data_loader.n_entities, data_loader.n_relations, data_loader.A_in)
    
    # Load the best model weights (epoch 480)
    best_model_path = models_dir / "model_epoch480.pth"
    if best_model_path.exists():
        model = load_model(model, str(best_model_path))
        print(f"   ✅ Loaded best model from: {best_model_path}")
    else:
        print(f"   ❌ Best model not found at: {best_model_path}")
        return
    
    model.to(device)
    
    # Generate recommendations for each user
    print(f"\n🎯 Generating recommendations...")
    
    recommendation_files = []
    for i, profile in enumerate(user_profiles, 1):
        user_id = profile['user_id']
        print(f"\n   {i}/5 Generating recommendations for User {user_id}...")
        
        try:
            # Generate recommendations
            recommendations, scores = generate_recommendations(
                model, data_loader, user_id, k=150, device=device
            )
            
            # Save recommendations
            rec_file = save_recommendations(
                user_id, profile, recommendations, scores, movies_data, output_dir
            )
            recommendation_files.append(rec_file)
            
            # Print sample recommendations
            print(f"       Top 5 recommendations:")
            for j in range(min(5, len(recommendations))):
                movie_id = recommendations[j]
                score = scores[j]
                movie_info = movies_data.get(movie_id, {'title': 'Unknown', 'genres': ['Unknown']})
                title = movie_info['title']
                print(f"         {j+1}. {title} (Score: {score:.4f})")
                
        except Exception as e:
            print(f"   ❌ Error generating recommendations for User {user_id}: {e}")
            continue
    
    # Final summary
    print(f"\n🎉 RECOMMENDATION GENERATION COMPLETE!")
    print(f"=" * 50)
    print(f"✅ Generated recommendations for {len(recommendation_files)} users")
    print(f"📁 Output directory: {output_dir}")
    print(f"📝 User profiles saved: {user_ids_file}")
    print(f"🎬 Recommendation files:")
    for rec_file in recommendation_files:
        print(f"   - {rec_file.name}")
    print(f"\n💡 You can use the selected_user_ids.json file to retrieve information for these users later.")

if __name__ == "__main__":
    main()
