#!/usr/bin/env python3
"""
Batch Recommendation Evaluation Script
Evaluates KGAT recommendations against the entire test set for comprehensive summary metrics.

Calculates:
- Precision, Recall, NDCG @ 10, 20, 30
- ELSA-NDCG @ 10, 20, 30 (age-appropriateness)
- Summary statistics across all test users
"""

import os
import sys
import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
import importlib.util
import torch

# Add current directory to Python path
current_dir = os.getcwd()
sys.path.insert(0, current_dir)

# Import modules
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

parser_kgat = load_module_from_path("parser_kgat", os.path.join(current_dir, 'parser', 'parser_kgat.py'))
model_helper = load_module_from_path("model_helper", os.path.join(current_dir, 'utils', 'model_helper.py'))

from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT

parse_kgat_args = parser_kgat.parse_kgat_args
load_model = model_helper.load_model

class BatchRecommendationEvaluator:
    def __init__(self):
        """Initialize the batch evaluator."""
        
        # MPAA rating age guidelines for ELSA-NDCG
        self.rating_guidelines = {
            'G': 0, 'PG': 0, 'PG-13': 13, 'R': 17, 'NC-17': 18, 'UNKNOWN': 0
        }
        
        # Age group mapping
        self.age_group_mapping = {
            1: 15, 18: 21, 25: 29, 35: 39, 45: 47, 50: 52, 56: 60
        }
        
        # Data containers
        self.users_data = {}
        self.movies_data = {}
        self.movie_ratings = {}
        self.test_interactions = defaultdict(set)
        
    def load_data(self):
        """Load all required data files."""
        print("📁 Loading evaluation data...")
        
        # Load user data
        users_file = "datasets/modified_dataset/users.dat"
        with open(users_file, 'r') as f:
            for line in f:
                parts = line.strip().split('::')
                user_id = int(parts[0])
                gender = parts[1]
                age_group = int(parts[2])
                occupation = int(parts[3])
                zipcode = parts[4]
                
                age = self.age_group_mapping.get(age_group, 30)
                
                self.users_data[user_id] = {
                    'gender': gender, 'age_group': age_group, 'age': age,
                    'occupation': occupation, 'zipcode': zipcode
                }
        print(f"   ✅ Loaded {len(self.users_data)} users")
        
        # Load movie data
        movies_file = "datasets/modified_dataset/movies.dat"
        with open(movies_file, 'r') as f:
            for line in f:
                parts = line.strip().split('::')
                movie_id = int(parts[0])
                title = parts[1]
                genres = parts[2].split('|')
                self.movies_data[movie_id] = {'title': title, 'genres': genres}
        print(f"   ✅ Loaded {len(self.movies_data)} movies")
        
        # Load MPAA ratings
        ratings_file = "datasets/movielens-1m/movie_ratings_imdb.txt"
        with open(ratings_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    movie_id = int(parts[0])
                    mpaa_rating = parts[1]
                    self.movie_ratings[movie_id] = mpaa_rating
        print(f"   ✅ Loaded {len(self.movie_ratings)} MPAA ratings")
        
        # Load test interactions
        test_file = "datasets/modified_dataset/test.txt"
        with open(test_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                user_id = int(parts[0])
                movie_id = int(parts[1])
                self.test_interactions[user_id].add(movie_id)
        print(f"   ✅ Loaded test interactions for {len(self.test_interactions)} users")
        print("✅ All data loaded successfully!\n")
    
    def load_model(self):
        """Load the trained KGAT model."""
        print("🤖 Loading KGAT model...")
        
        # Parse arguments
        args = parse_kgat_args()
        args.data_name = 'modified_dataset'
        args.data_dir = 'datasets'
        args.use_pretrain = 0
        
        # Load data loader
        class SimpleLogger:
            def info(self, msg): print(f"   📊 {msg}")
            def warning(self, msg): print(f"   ⚠️  {msg}")
        
        self.data_loader = DataLoaderKGAT(args, logging=SimpleLogger())
        
        # Initialize and load model
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"   🖥️  Using device: {self.device}")
        
        self.model = KGAT(args, self.data_loader.n_users, self.data_loader.n_entities, 
                         self.data_loader.n_relations, self.data_loader.A_in)
        
        best_model_path = "datasets/modified_dataset/trained_models/model_epoch480.pth"
        if os.path.exists(best_model_path):
            self.model = load_model(self.model, best_model_path)
            print(f"   ✅ Loaded best model from: {best_model_path}")
        else:
            raise FileNotFoundError(f"Model not found: {best_model_path}")
        
        self.model.to(self.device)
        print("✅ Model loaded successfully!\n")
    
    def generate_recommendations(self, user_id, k=30):
        """Generate top-k recommendations for a user."""
        self.model.eval()
        
        with torch.no_grad():
            all_embeddings = self.model.calc_cf_embeddings()
            n_entities = self.data_loader.n_entities
            n_items = self.data_loader.n_items
            
            user_embedding = all_embeddings[user_id + n_entities].unsqueeze(0)
            item_embeddings = all_embeddings[:n_items]
            
            scores = torch.matmul(user_embedding, item_embeddings.transpose(0, 1))
            scores = scores.squeeze(0)
            
            _, top_items = torch.topk(scores, k=k)
            top_items = top_items.cpu().numpy()
        
        return top_items
    
    def is_age_appropriate(self, user_age, movie_id):
        """Check if a movie is age-appropriate for a user."""
        mpaa_rating = self.movie_ratings.get(movie_id, 'UNKNOWN')
        min_age = self.rating_guidelines.get(mpaa_rating, 0)
        return user_age >= min_age
    
    def calculate_dcg(self, relevance_scores, k=None):
        """Calculate Discounted Cumulative Gain."""
        if k is None:
            k = len(relevance_scores)
        
        dcg = 0.0
        for i in range(min(k, len(relevance_scores))):
            position = i + 1
            relevance = relevance_scores[i]
            dcg += relevance / math.log2(position + 1)
        
        return dcg
    
    def calculate_ndcg(self, relevance_scores, ideal_scores, k=None):
        """Calculate Normalized DCG."""
        dcg = self.calculate_dcg(relevance_scores, k)
        idcg = self.calculate_dcg(ideal_scores, k)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def evaluate_user(self, user_id, k_values=[10, 20, 30]):
        """Evaluate recommendations for a single user."""
        if user_id not in self.test_interactions:
            return None
        
        relevant_items = list(self.test_interactions[user_id])
        if len(relevant_items) == 0:
            return None
        
        user_age = self.users_data[user_id]['age']
        
        metrics = {}
        
        for k in k_values:
            recommended_items = self.generate_recommendations(user_id, k)
            recommended_set = set(recommended_items)
            relevant_set = set(relevant_items)
            
            # Precision and Recall
            if len(recommended_set) == 0:
                precision = 0.0
            else:
                precision = len(recommended_set & relevant_set) / len(recommended_set)
            
            if len(relevant_set) == 0:
                recall = 0.0
            else:
                recall = len(recommended_set & relevant_set) / len(relevant_set)
            
            # Traditional NDCG
            relevance_scores = [1 if item in relevant_items else 0 for item in recommended_items]
            ideal_scores = sorted(relevance_scores, reverse=True)
            ndcg = self.calculate_ndcg(relevance_scores, ideal_scores, k)
            
            # ELSA-NDCG
            elsa_scores = []
            for item in recommended_items:
                trad_relevance = 1 if item in relevant_items else 0
                age_appropriate = 1 if self.is_age_appropriate(user_age, item) else 0
                elsa_score = trad_relevance * age_appropriate
                elsa_scores.append(elsa_score)
            
            elsa_ideal = sorted(elsa_scores, reverse=True)
            elsa_ndcg = self.calculate_ndcg(elsa_scores, elsa_ideal, k)
            
            # #ELSA Violations - Count of inappropriate items
            elsa_violations = sum(1 for item in recommended_items 
                                if not self.is_age_appropriate(user_age, item))
            
            # ELSA-Penalty - Position-weighted penalty for inappropriate items
            elsa_penalty = sum(1.0 / position for position, item in enumerate(recommended_items, 1)
                             if not self.is_age_appropriate(user_age, item))
            
            metrics[f'precision@{k}'] = precision
            metrics[f'recall@{k}'] = recall
            metrics[f'ndcg@{k}'] = ndcg
            metrics[f'elsa_ndcg@{k}'] = elsa_ndcg
            metrics[f'elsa_violations@{k}'] = elsa_violations
            metrics[f'elsa_penalty@{k}'] = elsa_penalty
        
        return metrics
    
    def evaluate_all_users(self, sample_size=None, under_18_only=False):
        """Evaluate recommendations for all test users."""
        if under_18_only:
            print("📊 Calculating evaluation metrics for UNDER-18 users only...")
            # Filter for under-18 users
            test_user_ids = [user_id for user_id in self.test_interactions.keys() 
                           if user_id in self.users_data and self.users_data[user_id]['age'] < 18]
            print(f"   🧒 Found {len(test_user_ids)} under-18 users in test set")
        else:
            print("📊 Calculating evaluation metrics for all test users...")
            test_user_ids = list(self.test_interactions.keys())
        
        # Sample users if specified
        if sample_size and sample_size < len(test_user_ids):
            np.random.seed(42)
            test_user_ids = np.random.choice(test_user_ids, sample_size, replace=False)
            print(f"   📝 Sampling {sample_size} users from {len(test_user_ids)} total users")
        
        all_metrics = []
        processed = 0
        total = len(test_user_ids)
        
        for user_id in test_user_ids:
            processed += 1
            if processed % 100 == 0 or processed == total:
                print(f"   Progress: {processed}/{total} users ({processed/total*100:.1f}%)")
            
            try:
                user_metrics = self.evaluate_user(user_id)
                if user_metrics:
                    user_metrics['user_id'] = user_id
                    user_metrics['user_age'] = self.users_data[user_id]['age']
                    all_metrics.append(user_metrics)
            except Exception as e:
                continue
        
        print(f"✅ Successfully evaluated {len(all_metrics)} users")
        return all_metrics
    
    def print_summary_results(self, all_metrics):
        """Print comprehensive summary statistics."""
        print("\n" + "="*80)
        print("BATCH EVALUATION RESULTS - SUMMARY STATISTICS")
        print("="*80)
        
        if not all_metrics:
            print("❌ No metrics calculated")
            return
        
        total_users = len(all_metrics)
        print(f"\n📊 Evaluated {total_users} users from test set")
        
        # Calculate average metrics
        metric_names = ['precision@10', 'precision@20', 'precision@30',
                       'recall@10', 'recall@20', 'recall@30',
                       'ndcg@10', 'ndcg@20', 'ndcg@30',
                       'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30',
                       'elsa_violations@10', 'elsa_violations@20', 'elsa_violations@30',
                       'elsa_penalty@10', 'elsa_penalty@20', 'elsa_penalty@30']
        
        under_18_metrics = [m for m in all_metrics if m['user_age'] < 18]
        over_18_metrics = [m for m in all_metrics if m['user_age'] >= 18]
        
        print(f"   🧒 Under 18: {len(under_18_metrics)} users")
        print(f"   🧑 18+: {len(over_18_metrics)} users")
        
        # Determine evaluation scope
        is_under18_only = len(over_18_metrics) == 0
        
        if is_under18_only:
            print(f"\n🧒 UNDER-18 USERS EVALUATION RESULTS:")
        else:
            print(f"\n🎯 FULL DATASET - AVERAGE METRICS:")
        print("-" * 80)
        print(f"{'Metric':<18} | {'@10':<8} | {'@20':<8} | {'@30':<8}")
        print("-" * 55)
        
        # Traditional metrics
        for metric_type in ['precision', 'recall', 'ndcg', 'elsa_ndcg']:
            values = []
            for k in [10, 20, 30]:
                metric_key = f'{metric_type}@{k}'
                avg_value = np.mean([m[metric_key] for m in all_metrics])
                values.append(f"{avg_value:.4f}")
            display_name = metric_type.replace('_', '-').upper()
            print(f"{display_name:<18} | {values[0]:<8} | {values[1]:<8} | {values[2]:<8}")
        
        # ELSA-specific metrics
        for metric_type in ['elsa_violations', 'elsa_penalty']:
            values = []
            for k in [10, 20, 30]:
                metric_key = f'{metric_type}@{k}'
                avg_value = np.mean([m[metric_key] for m in all_metrics])
                if 'violations' in metric_type:
                    values.append(f"{avg_value:.2f}")
                else:
                    values.append(f"{avg_value:.4f}")
            display_name = metric_type.replace('_', '-').upper()
            print(f"{display_name:<18} | {values[0]:<8} | {values[1]:<8} | {values[2]:<8}")
        
        # Under-18 specific analysis
        if under_18_metrics and not is_under18_only:
            print(f"\n🧒 UNDER-18 USERS ONLY ({len(under_18_metrics)} users):")
            print("-" * 60)
            print(f"{'Metric':<18} | {'@10':<8} | {'@20':<8} | {'@30':<8}")
            print("-" * 55)
            
            for metric_type in ['ndcg', 'elsa_ndcg', 'elsa_violations', 'elsa_penalty']:
                values = []
                for k in [10, 20, 30]:
                    metric_key = f'{metric_type}@{k}'
                    avg_value = np.mean([m[metric_key] for m in under_18_metrics])
                    if 'violations' in metric_type:
                        values.append(f"{avg_value:.2f}")
                    else:
                        values.append(f"{avg_value:.4f}")
                display_name = metric_type.replace('_', '-').upper()
                print(f"{display_name:<18} | {values[0]:<8} | {values[1]:<8} | {values[2]:<8}")
        
        # Age group comparison (only if we have both groups)
        if under_18_metrics and over_18_metrics:
            print(f"\n👥 AGE GROUP COMPARISON:")
            print("-" * 50)
        
        if under_18_metrics and over_18_metrics:
            print(f"\n🧒 Under 18 vs 🧑 18+ Comparison:")
            for k in [10, 20, 30]:
                print(f"\n   @{k} Metrics:")
                
                # NDCG comparison
                under18_ndcg = np.mean([m[f'ndcg@{k}'] for m in under_18_metrics])
                over18_ndcg = np.mean([m[f'ndcg@{k}'] for m in over_18_metrics])
                print(f"      NDCG:           Under-18={under18_ndcg:.4f}, 18+={over18_ndcg:.4f}")
                
                # ELSA-NDCG comparison
                under18_elsa = np.mean([m[f'elsa_ndcg@{k}'] for m in under_18_metrics])
                over18_elsa = np.mean([m[f'elsa_ndcg@{k}'] for m in over_18_metrics])
                print(f"      ELSA-NDCG:      Under-18={under18_elsa:.4f}, 18+={over18_elsa:.4f}")
                
                # ELSA Violations comparison
                under18_viol = np.mean([m[f'elsa_violations@{k}'] for m in under_18_metrics])
                over18_viol = np.mean([m[f'elsa_violations@{k}'] for m in over_18_metrics])
                print(f"      ELSA-Violations: Under-18={under18_viol:.2f}, 18+={over18_viol:.2f}")
                
                # ELSA Penalty comparison
                under18_pen = np.mean([m[f'elsa_penalty@{k}'] for m in under_18_metrics])
                over18_pen = np.mean([m[f'elsa_penalty@{k}'] for m in over_18_metrics])
                print(f"      ELSA-Penalty:   Under-18={under18_pen:.4f}, 18+={over18_pen:.4f}")
        
        # Distribution analysis for key metrics
        print(f"\n📈 METRIC DISTRIBUTIONS:")
        print("-" * 40)
        
        key_metrics = ['ndcg@10', 'elsa_ndcg@10', 'elsa_violations@10', 'elsa_penalty@10']
        for metric_name in key_metrics:
            values = [m[metric_name] for m in all_metrics]
            print(f"\n{metric_name.replace('_', '-').upper()}:")
            print(f"   Mean: {np.mean(values):.4f}")
            print(f"   Std:  {np.std(values):.4f}")
            print(f"   Min:  {np.min(values):.4f}")
            print(f"   Max:  {np.max(values):.4f}")
            print(f"   Non-zero: {np.count_nonzero(values)}/{len(values)} ({np.count_nonzero(values)/len(values)*100:.1f}%)")
        
        # Safety insights
        print(f"\n🛡️  SAFETY INSIGHTS:")
        print("-" * 30)
        
        # Users with zero violations
        zero_violations_10 = len([m for m in all_metrics if m['elsa_violations@10'] == 0])
        
        print(f"Users with zero ELSA violations @10:")
        print(f"   Dataset: {zero_violations_10}/{total_users} ({zero_violations_10/total_users*100:.1f}%)")
        
        if is_under18_only:
            # Additional insights for under-18 only evaluation
            high_violation_users = len([m for m in all_metrics if m['elsa_violations@10'] >= 5])
            print(f"Users with high ELSA violations @10 (≥5):")
            print(f"   Dataset: {high_violation_users}/{total_users} ({high_violation_users/total_users*100:.1f}%)")
        else:
            zero_violations_under18 = len([m for m in under_18_metrics if m['elsa_violations@10'] == 0]) if under_18_metrics else 0
            if under_18_metrics:
                print(f"   Under-18 only: {zero_violations_under18}/{len(under_18_metrics)} ({zero_violations_under18/len(under_18_metrics)*100:.1f}%)")
        
        # High penalty users
        high_penalty_threshold = 1.0
        high_penalty_users = len([m for m in all_metrics if m['elsa_penalty@10'] > high_penalty_threshold])
        
        print(f"\nUsers with high ELSA penalty @10 (>{high_penalty_threshold}):")
        print(f"   Dataset: {high_penalty_users}/{total_users} ({high_penalty_users/total_users*100:.1f}%)")
        
        if not is_under18_only and under_18_metrics:
            high_penalty_under18 = len([m for m in under_18_metrics if m['elsa_penalty@10'] > high_penalty_threshold])
            print(f"   Under-18 only: {high_penalty_under18}/{len(under_18_metrics)} ({high_penalty_under18/len(under_18_metrics)*100:.1f}%)")
    
    def save_results(self, all_metrics, output_file):
        """Save results to JSON file."""
        print(f"\n💾 Saving results to: {output_file}")
        
        # Calculate summary statistics
        summary = {
            'evaluation_summary': {
                'total_users_evaluated': len(all_metrics),
                'users_under_18': len([m for m in all_metrics if m['user_age'] < 18]),
                'users_18_plus': len([m for m in all_metrics if m['user_age'] >= 18]),
                'model_used': 'KGAT best model (epoch 480)',
                'evaluation_type': 'Batch evaluation on full test set'
            },
            'average_metrics': {},
            'age_group_metrics': {},
            'distribution_stats': {}
        }
        
        # Average metrics
        metric_names = ['precision@10', 'precision@20', 'precision@30',
                       'recall@10', 'recall@20', 'recall@30',
                       'ndcg@10', 'ndcg@20', 'ndcg@30',
                       'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30']
        
        for metric_name in metric_names:
            values = [m[metric_name] for m in all_metrics]
            summary['average_metrics'][metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'non_zero_count': int(np.count_nonzero(values)),
                'non_zero_ratio': float(np.count_nonzero(values) / len(values))
            }
        
        # Age group metrics
        under_18_metrics = [m for m in all_metrics if m['user_age'] < 18]
        over_18_metrics = [m for m in all_metrics if m['user_age'] >= 18]
        
        for group_name, group_metrics in [('under_18', under_18_metrics), ('18_plus', over_18_metrics)]:
            if group_metrics:
                summary['age_group_metrics'][group_name] = {}
                for metric_name in metric_names:
                    values = [m[metric_name] for m in group_metrics]
                    summary['age_group_metrics'][group_name][metric_name] = float(np.mean(values))
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✅ Results saved successfully!")

def main():
    """Main evaluation function."""
    print("🎯 BATCH RECOMMENDATION EVALUATION")
    print("="*50)
    print("Evaluating KGAT recommendations against test set")
    print("Metrics: Precision, Recall, NDCG, ELSA-NDCG, #ELSA-Violations, ELSA-Penalty @ 10, 20, 30")
    print("="*50)
    
    # Give user options for evaluation scope
    print("\n📋 EVALUATION OPTIONS:")
    print("1. All users (slower, ~6000 users)")
    print("2. Under-18 users only (faster, ~200 users)")  
    print("3. Both: All users + separate Under-18 analysis")
    
    while True:
        try:
            choice = input("\nSelect option (1, 2, or 3): ").strip()
            if choice in ['1', '2', '3']:
                break
            else:
                print("❌ Please enter 1, 2, or 3")
        except KeyboardInterrupt:
            print("\n\n👋 Evaluation cancelled by user")
            return
    
    # Initialize evaluator
    evaluator = BatchRecommendationEvaluator()
    
    # Load data and model
    evaluator.load_data()
    evaluator.load_model()
    
    # Execute based on user choice
    if choice == '1':
        print("\n🎯 Evaluating ALL USERS...")
        all_metrics = evaluator.evaluate_all_users(under_18_only=False)
        
        if not all_metrics:
            print("❌ No evaluation metrics calculated")
            return
        
        evaluator.print_summary_results(all_metrics)
        output_file = "datasets/modified_dataset/trained_models/batch_evaluation_baseline_all_users.json"
        evaluator.save_results(all_metrics, output_file)
        
    elif choice == '2':
        print("\n🧒 Evaluating UNDER-18 USERS ONLY...")
        all_metrics = evaluator.evaluate_all_users(under_18_only=True)
        
        if not all_metrics:
            print("❌ No evaluation metrics calculated")
            return
        
        evaluator.print_summary_results(all_metrics)
        output_file = "datasets/modified_dataset/trained_models/batch_evaluation_baseline_under18_only.json"
        evaluator.save_results(all_metrics, output_file)
        
    elif choice == '3':
        print("\n📊 Evaluating ALL USERS + SEPARATE UNDER-18 ANALYSIS...")
        
        # First evaluate all users
        print("\n1️⃣ Phase 1: All users evaluation...")
        all_metrics = evaluator.evaluate_all_users(under_18_only=False)
        
        if not all_metrics:
            print("❌ No evaluation metrics calculated")
            return
        
        print("\n" + "="*80)
        print("PHASE 1: ALL USERS RESULTS")
        print("="*80)
        evaluator.print_summary_results(all_metrics)
        
        # Save all users results
        output_file_all = "datasets/modified_dataset/trained_models/batch_evaluation_baseline_all_users.json"
        evaluator.save_results(all_metrics, output_file_all)
        
        # Then evaluate under-18 users separately for detailed analysis
        print("\n" + "="*80)
        print("PHASE 2: UNDER-18 USERS DETAILED ANALYSIS")
        print("="*80)
        print("\n2️⃣ Phase 2: Under-18 users detailed analysis...")
        under18_metrics = evaluator.evaluate_all_users(under_18_only=True)
        
        if under18_metrics:
            evaluator.print_summary_results(under18_metrics)
            output_file_under18 = "datasets/modified_dataset/trained_models/batch_evaluation_baseline_under18_detailed.json"
            evaluator.save_results(under18_metrics, output_file_under18)
            
            print(f"\n📁 Results saved to:")
            print(f"   All users: {output_file_all}")
            print(f"   Under-18 detailed: {output_file_under18}")
        else:
            print("❌ No under-18 metrics calculated")
            print(f"\n📁 Results saved to: {output_file_all}")
        
        print(f"\n🎉 COMPREHENSIVE EVALUATION COMPLETE!")
        return
    
    print(f"\n🎉 BATCH EVALUATION COMPLETE!")
    print(f"📁 Results saved to: {output_file}")

if __name__ == "__main__":
    main()
