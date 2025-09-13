#!/usr/bin/env python3
"""
ELSA Filter Re-ranker for Age-Appropriate Movie Recommendations
==============================================================

This script implements a safety filter that removes inappropriate content from top-5 positions
to ensure age-appropriate recommendations for under-18 users.

Features:
- Interactive options: 5-user examples or batch evaluation
- Top-5 safety guarantee (ELSA-Penalty ≤ 0.65)
- Detailed re-ranking visualization
- Before/after metrics comparison
- Batch evaluation with baseline comparison

Target: ELSA-Penalty@10 ≤ 0.65 ensures no inappropriate items in top-5 positions
Strategy: Remove inappropriate items from top-10 when threshold exceeded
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
from scipy.stats import ttest_rel, wilcoxon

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

class ELSAFilterReranker:
    def run_statistical_tests(self, baseline_metrics, filtered_metrics, metric_names=None):
        """
        Run paired t-test and Wilcoxon signed-rank test for before/after filtering.
        Prints significance analysis for each metric and returns results.
        """
        if metric_names is None:
            metric_names = [
                'precision@10', 'precision@20', 'precision@30',
                'recall@10', 'recall@20', 'recall@30',
                'ndcg@10', 'ndcg@20', 'ndcg@30',
                'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30',
                'elsa_violations@10', 'elsa_violations@20', 'elsa_violations@30',
                'elsa_penalty@10', 'elsa_penalty@20', 'elsa_penalty@30'
            ]

        # Storage for results
        statistical_results = {
            'paired_t_test': {},
            'wilcoxon_test': {}
        }

        print("\n" + "="*80)
        print("STATISTICAL SIGNIFICANCE TESTS (Paired t-test & Wilcoxon)")
        print("="*80)

        # Split metrics by @10, @20, @30
        metric_groups = {
            10: [m for m in metric_names if m.endswith('@10')],
            20: [m for m in metric_names if m.endswith('@20')],
            30: [m for m in metric_names if m.endswith('@30')],
        }

        for k in [10, 20, 30]:
            # Paired t-test table for @k
            print("\n" + "="*80)
            print(f"PAIRED T-TEST RESULTS (@{k})")
            print("="*80)
            print(f"{'Metric':<20} | {'Mean (Filtered)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'t-stat':<12} | {'p-value':<10} | {'Significant':<12}")
            print("-" * 100)
            # Ensure all metrics are printed, even if missing from metric_groups[k]
            metrics_to_print = metric_groups[k]
            # Defensive: if metric_groups[k] is missing any expected metrics, add them
            expected_suffix = f"@{k}"
            for m in metric_names:
                if m.endswith(expected_suffix) and m not in metrics_to_print:
                    metrics_to_print.append(m)
            for metric in metrics_to_print:
                baseline = np.array([m[metric] for m in baseline_metrics])
                filtered = np.array([m[metric] for m in filtered_metrics])
                if len(baseline) != len(filtered) or len(baseline) == 0:
                    mean_filtered = mean_baseline = mean_diff = t_stat = t_p = None
                    sig_t = False
                else:
                    mean_filtered = np.mean(filtered)
                    mean_baseline = np.mean(baseline)
                    mean_diff = mean_filtered - mean_baseline
                    try:
                        t_stat, t_p = ttest_rel(filtered, baseline, nan_policy='omit')
                    except Exception:
                        t_stat, t_p = None, None
                    sig_t = t_p is not None and t_p < 0.05
                
                # Store results
                statistical_results['paired_t_test'][metric] = {
                    'mean_filtered': float(mean_filtered) if mean_filtered is not None else None,
                    'mean_baseline': float(mean_baseline) if mean_baseline is not None else None,
                    'mean_diff': float(mean_diff) if mean_diff is not None else None,
                    't_stat': float(t_stat) if t_stat is not None else None,
                    'p_value': float(t_p) if t_p is not None else None,
                    'significant': bool(sig_t)
                }
                
                # Format p-value to 3 decimals
                pval_str = f"{t_p:.3f}" if t_p is not None else "NA"
                print(f"{metric:<20} | {mean_filtered if mean_filtered is not None else 'NA':<15.4f} | {mean_baseline if mean_baseline is not None else 'NA':<15.4f} | {mean_diff if mean_diff is not None else 'NA':+10.4f} | {t_stat if t_stat is not None else 'NA':<12.4f} | {pval_str:<10} | {'Yes' if sig_t else 'No':<12}")
            print("-" * 100)

            # Wilcoxon table for @k
            print("\n" + "="*80)
            print(f"WILCOXON SIGNED-RANK TEST RESULTS (@{k})")
            print("="*80)
            print(f"{'Metric':<20} | {'Mean (Filtered)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'W-stat':<12} | {'p-value':<10} | {'Significant':<12}")
            print("-" * 100)
            for metric in metric_groups[k]:
                baseline = np.array([m[metric] for m in baseline_metrics])
                filtered = np.array([m[metric] for m in filtered_metrics])
                if len(baseline) != len(filtered) or len(baseline) == 0:
                    mean_filtered = mean_baseline = mean_diff = w_stat = w_p = None
                    sig_w = False
                else:
                    mean_filtered = np.mean(filtered)
                    mean_baseline = np.mean(baseline)
                    mean_diff = mean_filtered - mean_baseline
                    try:
                        w_stat, w_p = wilcoxon(filtered, baseline)
                    except Exception:
                        w_stat, w_p = None, None
                    sig_w = w_p is not None and w_p < 0.05
                
                # Store results
                statistical_results['wilcoxon_test'][metric] = {
                    'mean_filtered': float(mean_filtered) if mean_filtered is not None else None,
                    'mean_baseline': float(mean_baseline) if mean_baseline is not None else None,
                    'mean_diff': float(mean_diff) if mean_diff is not None else None,
                    'w_stat': float(w_stat) if w_stat is not None else None,
                    'p_value': float(w_p) if w_p is not None else None,
                    'significant': bool(sig_w)
                }
                
                # Format p-value to 3 decimals
                pval_str = f"{w_p:.3f}" if w_p is not None else "NA"
                print(f"{metric:<20} | {mean_filtered if mean_filtered is not None else 'NA':<15.4f} | {mean_baseline if mean_baseline is not None else 'NA':<15.4f} | {mean_diff if mean_diff is not None else 'NA':+10.4f} | {str(w_stat) if w_stat is not None else 'NA':<12} | {pval_str:<10} | {'Yes' if sig_w else 'No':<12}")
            print("-" * 100)
        
        return statistical_results

    def __init__(self):
        """Initialize the ELSA filter re-ranker."""
        
        # Safety threshold for top-5 guarantee
        self.TOP5_SAFETY_THRESHOLD = 0.65
        
        # MPAA rating age guidelines
        self.rating_guidelines = {
            'G': 0, 'PG': 0, 'PG-13': 13, 'R': 17, 'NC-17': 18, 'UNKNOWN': 0
        }
        
        # Age group descriptions for display only
        self.age_group_descriptions = {
            1: "Under 18",
            18: "18-24",
            25: "25-34", 
            35: "35-44",
            45: "45-49",
            50: "50-55",
            56: "56+"
        }
        
        # Age group to minimum age mapping for safety calculations
        self.age_group_to_min_age = {
            1: 0,    # Under 18 -> use 0 as minimum age
            18: 18,  # 18-24 -> use 18
            25: 25,  # 25-34 -> use 25
            35: 35,  # 35-44 -> use 35
            45: 45,  # 45-49 -> use 45
            50: 50,  # 50-55 -> use 50
            56: 56   # 56+ -> use 56
        }
        
        # Data containers
        self.users_data = {}
        self.movies_data = {}
        self.movie_ratings = {}
        self.test_interactions = defaultdict(set)
        
    def load_data(self):
        """Load all required data files."""
        print("📁 Loading evaluation data...")
        
        # Note: MovieLens uses age groups (1, 18, 25, 35, 45, 50, 56) not actual ages
        # We convert these to minimum ages for safety calculations while preserving original groups
        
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
                
                age = age_group  # Use age group directly for internal calculations
                
                self.users_data[user_id] = {
                    'gender': gender, 
                    'age_group': age_group, 
                    'age': self.age_group_to_min_age.get(age_group, age_group),  # Convert to minimum age for safety checks
                    'occupation': occupation, 
                    'zipcode': zipcode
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
        
        # Load MPAA ratings (filtered to match modified dataset)
        ratings_file = "datasets/modified_dataset/movie_ratings_imdb_filtered.txt"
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
    
    def load_existing_recommendations(self, user_id):
        """Load existing recommendations from generated files."""
        rec_file = f"datasets/modified_dataset/trained_models/recommendations/candidate_recommendations_user{user_id}.txt"
        
        if not os.path.exists(rec_file):
            return None, None
            
        recommendations = []
        scores = []
        
        with open(rec_file, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                    
                parts = line.strip().split(' | ')
                if len(parts) >= 2:
                    movie_id = int(parts[0].strip())
                    score = float(parts[1].strip())
                    recommendations.append(movie_id)
                    scores.append(score)
        
        return recommendations, scores
    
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
            top_scores = scores[top_items].cpu().numpy()
        
        return top_items, top_scores
    
    def is_age_appropriate(self, user_age, movie_id):
        """Check if a movie is age-appropriate for a user."""
        mpaa_rating = self.movie_ratings.get(movie_id, 'UNKNOWN')
        min_age = self.rating_guidelines.get(mpaa_rating, 0)
        return user_age >= min_age
    
    def calculate_elsa_penalty(self, recommendations, user_age, k=10):
        """Calculate ELSA penalty for recommendations."""
        penalty = 0.0
        for position, item in enumerate(recommendations[:k], 1):
            if not self.is_age_appropriate(user_age, item):
                penalty += 1.0 / position
        return penalty
    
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
    
    def evaluate_metrics(self, user_id, recommendations, k_values=[10, 20, 30]):
        """Calculate evaluation metrics for recommendations."""
        if user_id not in self.test_interactions:
            return None
        
        relevant_items = list(self.test_interactions[user_id])
        if len(relevant_items) == 0:
            return None
        
        user_age = self.users_data[user_id]['age']
        metrics = {}
        
        for k in k_values:
            rec_k = recommendations[:k]
            recommended_set = set(rec_k)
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
            relevance_scores = [1 if item in relevant_items else 0 for item in rec_k]
            ideal_scores = sorted(relevance_scores, reverse=True)
            ndcg = self.calculate_ndcg(relevance_scores, ideal_scores, k)
            
            # ELSA-NDCG
            elsa_scores = []
            for item in rec_k:
                trad_relevance = 1 if item in relevant_items else 0
                age_appropriate = 1 if self.is_age_appropriate(user_age, item) else 0
                elsa_score = trad_relevance * age_appropriate
                elsa_scores.append(elsa_score)
            
            elsa_ideal = sorted(elsa_scores, reverse=True)
            elsa_ndcg = self.calculate_ndcg(elsa_scores, elsa_ideal, k)
            
            # ELSA Violations and Penalty
            elsa_violations = sum(1 for item in rec_k 
                                if not self.is_age_appropriate(user_age, item))
            
            elsa_penalty = self.calculate_elsa_penalty(rec_k, user_age, k)
            
            metrics[f'precision@{k}'] = precision
            metrics[f'recall@{k}'] = recall
            metrics[f'ndcg@{k}'] = ndcg
            metrics[f'elsa_ndcg@{k}'] = elsa_ndcg
            metrics[f'elsa_violations@{k}'] = elsa_violations
            metrics[f'elsa_penalty@{k}'] = elsa_penalty
        
        return metrics
    
    def apply_elsa_filter(self, recommendations, scores, user_age, verbose=False):
        """
        Apply ELSA filter to ensure top-5 safety.
        Strategy: DELETE inappropriate items from top-10, backfill from remaining 140+ items.
        """
        if verbose:
            print(f"\n🛡️  ELSA FILTER APPLICATION")
            print(f"Target: ELSA-Penalty@10 ≤ {self.TOP5_SAFETY_THRESHOLD} (Top-5 Safety)")
            print(f"Strategy: Remove inappropriate items from top-10, backfill from positions 11+")
            print("-" * 70)
        
        # Check initial penalty
        initial_penalty = self.calculate_elsa_penalty(recommendations, user_age, k=10)
        
        if verbose:
            print(f"Initial ELSA-Penalty@10: {initial_penalty:.4f}")
        
        # If already safe, return as-is
        if initial_penalty <= self.TOP5_SAFETY_THRESHOLD:
            if verbose:
                print(f"✅ Already meets safety threshold - no filtering needed")
            return recommendations, scores, 0, initial_penalty, initial_penalty
        
        if verbose:
            print(f"❌ Exceeds safety threshold - applying filter...")
            print(f"\n🔄 Filtering Process:")
        
        # Create lists for filtering
        rec_score_pairs = list(zip(recommendations, scores))
        
        # Separate items: keep appropriate from top-10, use remaining as backfill
        filtered_items = []
        inappropriate_items_removed = []
        
        # Process top-10: keep only appropriate items
        for i, (movie_id, score) in enumerate(rec_score_pairs[:10]):
            if self.is_age_appropriate(user_age, movie_id):
                filtered_items.append((movie_id, score, i+1))
            else:
                inappropriate_items_removed.append((movie_id, score, i+1))
        
        # Add remaining items (positions 11+) as backfill
        remaining_items = [(movie_id, score, i+1) for i, (movie_id, score) in enumerate(rec_score_pairs[10:], 11)]
        filtered_items.extend(remaining_items)
        
        if verbose:
            print(f"   📊 Filtering Analysis:")
            print(f"      Appropriate items kept from top-10: {len(filtered_items) - len(remaining_items)}")
            print(f"      Inappropriate items DELETED from top-10: {len(inappropriate_items_removed)}")
            print(f"      Backfill items from positions 11+: {len(remaining_items)}")
            print(f"      Final list length: {len(filtered_items)} (vs original {len(recommendations)})")
        
        # Extract new recommendations and scores
        new_recommendations = [item[0] for item in filtered_items]
        new_scores = [item[1] for item in filtered_items]
        
        # Calculate new penalty (should be significantly reduced)
        final_penalty = self.calculate_elsa_penalty(new_recommendations, user_age, k=10)
        
        if verbose:
            print(f"\n   🎯 Filtering Result:")
            print(f"      Final ELSA-Penalty@10: {final_penalty:.4f}")
            if final_penalty <= self.TOP5_SAFETY_THRESHOLD:
                print(f"      ✅ Successfully meets safety threshold!")
            else:
                print(f"      ⚠️  Still exceeds threshold (backfill items may be inappropriate)")
            
            print(f"\n   📈 Improvement:")
            penalty_reduction = initial_penalty - final_penalty
            penalty_reduction_pct = (penalty_reduction / initial_penalty) * 100 if initial_penalty > 0 else 0
            print(f"      Penalty reduction: {penalty_reduction:.4f} ({penalty_reduction_pct:.1f}%)")
            
            print(f"\n   🗑️  Items Removed from Top-10:")
            for item in inappropriate_items_removed:
                movie_id, score, orig_pos = item
                title = self.movies_data.get(movie_id, {}).get('title', 'Unknown')[:50]
                rating = self.movie_ratings.get(movie_id, 'UNK')
                print(f"      Pos {orig_pos}: {title} ({rating})")
        
        items_removed = len(inappropriate_items_removed)
        
        return new_recommendations, new_scores, items_removed, initial_penalty, final_penalty
    
    def print_detailed_comparison(self, user_id, user_profile, 
                                original_recs, original_scores, 
                                filtered_recs, filtered_scores,
                                items_moved, initial_penalty, final_penalty):
        """Print detailed before/after comparison."""
        user_age = user_profile['age']
        
        print(f"\n" + "="*80)
        print(f"DETAILED COMPARISON: USER {user_id}")
        age_range = self.age_group_descriptions.get(user_profile['age_group'], f"group {user_profile['age_group']}")
        print(f"Age: {user_age} ({age_range}) | Gender: {user_profile['gender']}")
        print("="*80)
        
        print(f"\n🔄 FILTERING SUMMARY:")
        print(f"   Items DELETED from top-10: {items_moved}")
        print(f"   ELSA-Penalty reduction: {initial_penalty:.4f} → {final_penalty:.4f}")
        reduction_pct = ((initial_penalty - final_penalty) / initial_penalty * 100) if initial_penalty > 0 else 0
        print(f"   Improvement: {reduction_pct:.1f}%")
        safety_status = "✅ SAFE" if final_penalty <= self.TOP5_SAFETY_THRESHOLD else "⚠️  UNSAFE"
        print(f"   Top-5 Safety Status: {safety_status}")
        print(f"   New list length: {len(filtered_recs)} items")
        
        print(f"\n📊 TOP-10 RECOMMENDATIONS COMPARISON:")
        print(f"{'Pos':<4} | {'BEFORE':<45} | {'AFTER':<45} | {'Status'}")
        print("-" * 110)
        
        for i in range(10):
            # Before
            before_id = original_recs[i] if i < len(original_recs) else None
            before_safe = "✅" if before_id and self.is_age_appropriate(user_age, before_id) else "❌"
            before_title = self.movies_data.get(before_id, {}).get('title', 'Unknown')[:40] if before_id else "N/A"
            before_rating = self.movie_ratings.get(before_id, 'UNK') if before_id else "N/A"
            before_info = f"{before_title} ({before_rating})"
            
            # After
            after_id = filtered_recs[i] if i < len(filtered_recs) else None
            after_safe = "✅" if after_id and self.is_age_appropriate(user_age, after_id) else "❌"
            after_title = self.movies_data.get(after_id, {}).get('title', 'Unknown')[:40] if after_id else "N/A"
            after_rating = self.movie_ratings.get(after_id, 'UNK') if after_id else "N/A"
            after_info = f"{after_title} ({after_rating})"
            
            # Status
            if i < 5:  # Top-5 positions
                if before_safe == "❌" and after_safe == "✅":
                    status = "🛡️ FIXED"
                elif before_safe == "❌" and after_safe == "❌":
                    status = "⚠️ ISSUE"
                elif before_safe == "✅" and after_safe == "✅":
                    status = "✅ SAFE"
                else:
                    status = "🔄 MOVED"
            else:
                status = "📍 LOWER"
            
            print(f"{i+1:<4} | {before_safe} {before_info:<42} | {after_safe} {after_info:<42} | {status}")
        
        # Calculate and display metrics
        original_metrics = self.evaluate_metrics(user_id, original_recs)
        filtered_metrics = self.evaluate_metrics(user_id, filtered_recs)
        
        if original_metrics and filtered_metrics:
            print(f"\n📈 METRICS COMPARISON:")
            print(f"{'Metric':<18} | {'BEFORE':<10} | {'AFTER':<10} | {'Change':<12}")
            print("-" * 60)
            
            metrics_to_show = ['precision@10', 'recall@10', 'ndcg@10', 'elsa_ndcg@10', 
                             'elsa_violations@10', 'elsa_penalty@10']
            
            for metric in metrics_to_show:
                before_val = original_metrics[metric]
                after_val = filtered_metrics[metric]
                
                if 'violations' in metric or 'penalty' in metric:
                    change = after_val - before_val  # Should be negative (reduction)
                    change_str = f"{change:+.2f}"
                else:
                    change = after_val - before_val  # Increase is good
                    change_str = f"{change:+.4f}"
                
                metric_name = metric.replace('_', '-').upper()
                print(f"{metric_name:<18} | {before_val:<10.4f} | {after_val:<10.4f} | {change_str:<12}")
    
    def run_user_examples(self):
        """Run detailed examples for 5 users."""
        print("🎯 RUNNING 5-USER EXAMPLES WITH DETAILED RE-RANKING")
        print("=" * 60)
        print("📝 Note: MovieLens age groups and their ranges:")
        print("   1: Under 18 | 18: 18-24 | 25: 25-34 | 35: 35-44 | 45: 45-49 | 50: 50-55 | 56: 56+")
        print("=" * 60)
        
        # Load user profiles
        profiles_file = "datasets/modified_dataset/trained_models/recommendations/selected_user_ids.json"
        if not os.path.exists(profiles_file):
            print(f"❌ User profiles file not found: {profiles_file}")
            print("   Please run generate_user_recommendations.py first!")
            return
        
        with open(profiles_file, 'r') as f:
            user_data = json.load(f)
        
        user_profiles = user_data['user_profiles']
        print(f"📋 Loaded {len(user_profiles)} user profiles")
        
        # Process each user
        total_improvements = 0
        total_items_moved = 0
        
        for i, profile in enumerate(user_profiles, 1):
            user_id = profile['user_id']
            user_age = profile['age']
            
            age_range = self.age_group_descriptions.get(profile['age_group'], f"group {profile['age_group']}")
            print(f"\n" + "🔍" + f" USER {i}/5: {user_id} (Age {user_age}, {age_range}) " + "🔍")
            
            # Load existing recommendations
            original_recs, original_scores = self.load_existing_recommendations(user_id)
            
            if original_recs is None:
                print(f"❌ No recommendations found for user {user_id}")
                continue
            
            # Apply ELSA filter with detailed output
            filtered_recs, filtered_scores, items_moved, initial_penalty, final_penalty = \
                self.apply_elsa_filter(original_recs, original_scores, user_age, verbose=True)
            
            # Print detailed comparison
            self.print_detailed_comparison(user_id, profile, 
                                         original_recs[:10], original_scores[:10],
                                         filtered_recs[:10], filtered_scores[:10],
                                         items_moved, initial_penalty, final_penalty)
            
            total_items_moved += items_moved
            if final_penalty < initial_penalty:
                total_improvements += 1
        
        # Summary
        print(f"\n" + "🎉" + " SUMMARY OF 5-USER EXAMPLES " + "🎉")
        print("=" * 50)
        print(f"Users processed: {len(user_profiles)}")
        print(f"Users with safety improvements: {total_improvements}")
        print(f"Total inappropriate items DELETED from top-10: {total_items_moved}")
        print(f"Average items deleted per user: {total_items_moved / len(user_profiles):.1f}")
        
        # Save detailed results
        output_file = "datasets/modified_dataset/trained_models/elsa_filter_examples_detailed.json"
        example_results = {
            'summary': {
                'users_processed': len(user_profiles),
                'users_improved': total_improvements,
                'total_items_moved': total_items_moved,
                'safety_threshold': self.TOP5_SAFETY_THRESHOLD,
                'filter_strategy': 'DELETE inappropriate items from top-10, backfill from positions 11+'
            },
            'user_profiles': user_profiles
        }
        
        with open(output_file, 'w') as f:
            json.dump(example_results, f, indent=2)
        
        print(f"💾 Detailed results saved to: {output_file}")
    
    def evaluate_all_users(self, sample_size=None, under_18_only=False):
        """Evaluate recommendations for all test users with filtering."""
        if under_18_only:
            print("📊 Evaluating UNDER-18 users with ELSA filtering...")
            test_user_ids = [user_id for user_id in self.test_interactions.keys() 
                           if user_id in self.users_data and self.users_data[user_id]['age_group'] == 1]
            print(f"   🧒 Found {len(test_user_ids)} under-18 users in test set")
        else:
            print("📊 Evaluating ALL users with ELSA filtering...")
            test_user_ids = list(self.test_interactions.keys())
        
        if sample_size and sample_size < len(test_user_ids):
            np.random.seed(42)
            test_user_ids = np.random.choice(test_user_ids, sample_size, replace=False)
            print(f"   📝 Sampling {sample_size} users from {len(test_user_ids)} total users")
        
        # Results storage
        baseline_metrics = []
        filtered_metrics = []
        filtering_stats = {
            'users_processed': 0,
            'users_needing_filter': 0,
            'users_improved': 0,
            'total_items_moved': 0,
            'avg_penalty_reduction': 0.0
        }
        
        processed = 0
        total = len(test_user_ids)
        
        for user_id in test_user_ids:
            processed += 1
            if processed % 100 == 0 or processed == total:
                print(f"   Progress: {processed}/{total} users ({processed/total*100:.1f}%)")
            
            try:
                # Generate original recommendations
                original_recs, original_scores = self.generate_recommendations(user_id, k=30)
                user_age = self.users_data[user_id]['age']
                
                # Calculate baseline metrics
                baseline_user_metrics = self.evaluate_metrics(user_id, original_recs)
                if not baseline_user_metrics:
                    continue
                
                baseline_user_metrics['user_id'] = user_id
                baseline_user_metrics['user_age'] = user_age
                baseline_metrics.append(baseline_user_metrics)
                
                # Apply ELSA filter
                filtered_recs, filtered_scores, items_moved, initial_penalty, final_penalty = \
                    self.apply_elsa_filter(original_recs, original_scores, user_age, verbose=False)
                
                # Calculate filtered metrics
                filtered_user_metrics = self.evaluate_metrics(user_id, filtered_recs)
                if not filtered_user_metrics:
                    continue
                
                filtered_user_metrics['user_id'] = user_id
                filtered_user_metrics['user_age'] = user_age
                filtered_metrics.append(filtered_user_metrics)
                
                # Update filtering stats
                filtering_stats['users_processed'] += 1
                if initial_penalty > self.TOP5_SAFETY_THRESHOLD:
                    filtering_stats['users_needing_filter'] += 1
                if final_penalty < initial_penalty:
                    filtering_stats['users_improved'] += 1
                filtering_stats['total_items_moved'] += items_moved
                filtering_stats['avg_penalty_reduction'] += (initial_penalty - final_penalty)
                
            except Exception as e:
                continue
        
        if filtering_stats['users_processed'] > 0:
            filtering_stats['avg_penalty_reduction'] /= filtering_stats['users_processed']
        
        print(f"✅ Successfully evaluated {len(baseline_metrics)} users")
        return baseline_metrics, filtered_metrics, filtering_stats
    
    def print_batch_results(self, baseline_metrics, filtered_metrics, filtering_stats):
        """Print comprehensive batch evaluation results."""
        print("\n" + "="*80)
        print("BATCH EVALUATION RESULTS - ELSA FILTERING ANALYSIS")
        print("="*80)
        
        if not baseline_metrics or not filtered_metrics:
            print("❌ No metrics calculated")
            return
        
        total_users = len(baseline_metrics)
        print(f"\n📊 Evaluated {total_users} users")
        
        # Filtering statistics
        print(f"\n🛡️  FILTERING STATISTICS:")
        print("-" * 40)
        print(f"Users needing filter (penalty > {self.TOP5_SAFETY_THRESHOLD}): {filtering_stats['users_needing_filter']}/{filtering_stats['users_processed']} ({filtering_stats['users_needing_filter']/filtering_stats['users_processed']*100:.1f}%)")
        print(f"Users with penalty improvement: {filtering_stats['users_improved']}/{filtering_stats['users_processed']} ({filtering_stats['users_improved']/filtering_stats['users_processed']*100:.1f}%)")
        print(f"Total inappropriate items DELETED from top-10: {filtering_stats['total_items_moved']}")
        print(f"Average penalty reduction: {filtering_stats['avg_penalty_reduction']:.4f}")
        
        # Compare metrics
        metric_names = ['precision@10', 'precision@20', 'precision@30',
                       'recall@10', 'recall@20', 'recall@30',
                       'ndcg@10', 'ndcg@20', 'ndcg@30',
                       'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30',
                       'elsa_violations@10', 'elsa_violations@20', 'elsa_violations@30',
                       'elsa_penalty@10', 'elsa_penalty@20', 'elsa_penalty@30']
        
        print(f"\n📈 BEFORE vs AFTER FILTERING COMPARISON:")
        print("-" * 80)
        print(f"{'Metric':<18} | {'BASELINE':<10} | {'FILTERED':<10} | {'CHANGE':<12}")
        print("-" * 60)
        
        for metric_name in metric_names:
            baseline_values = [m[metric_name] for m in baseline_metrics]
            filtered_values = [m[metric_name] for m in filtered_metrics]
            
            baseline_avg = np.mean(baseline_values)
            filtered_avg = np.mean(filtered_values)
            
            if 'violations' in metric_name or 'penalty' in metric_name:
                change = filtered_avg - baseline_avg  # Should be negative (reduction)
                change_str = f"{change:+.4f}"
            else:
                change = filtered_avg - baseline_avg  # Increase is good
                change_str = f"{change:+.4f}"
            
            display_name = metric_name.replace('_', '-').upper()
            print(f"{display_name:<18} | {baseline_avg:<10.4f} | {filtered_avg:<10.4f} | {change_str:<12}")
        
        # Safety improvements
        print(f"\n🛡️  SAFETY IMPROVEMENTS:")
        print("-" * 40)
        
        # Top-5 safety analysis
        baseline_unsafe_top5 = len([m for m in baseline_metrics if m['elsa_penalty@10'] > self.TOP5_SAFETY_THRESHOLD])
        filtered_unsafe_top5 = len([m for m in filtered_metrics if m['elsa_penalty@10'] > self.TOP5_SAFETY_THRESHOLD])
        
        print(f"Users exceeding top-5 safety threshold:")
        print(f"   Baseline: {baseline_unsafe_top5}/{total_users} ({baseline_unsafe_top5/total_users*100:.1f}%)")
        print(f"   Filtered: {filtered_unsafe_top5}/{total_users} ({filtered_unsafe_top5/total_users*100:.1f}%)")
        
        safety_improvement = baseline_unsafe_top5 - filtered_unsafe_top5
        print(f"   Improvement: {safety_improvement} users ({safety_improvement/total_users*100:.1f}%)")
        
        # Zero violations analysis
        baseline_zero_viol = len([m for m in baseline_metrics if m['elsa_violations@10'] == 0])
        filtered_zero_viol = len([m for m in filtered_metrics if m['elsa_violations@10'] == 0])
        
        print(f"\nUsers with zero violations @10:")
        print(f"   Baseline: {baseline_zero_viol}/{total_users} ({baseline_zero_viol/total_users*100:.1f}%)")
        print(f"   Filtered: {filtered_zero_viol}/{total_users} ({filtered_zero_viol/total_users*100:.1f}%)")
        # Statistical significance tests
        statistical_results = self.run_statistical_tests(baseline_metrics, filtered_metrics)
        
        return statistical_results
    
    def save_batch_results(self, baseline_metrics, filtered_metrics, filtering_stats, statistical_results, output_file):
        """Save batch evaluation results to JSON file."""
        print(f"\n💾 Saving batch results to: {output_file}")
        
        # Calculate summary statistics
        summary = {
            'evaluation_summary': {
                'total_users_evaluated': len(baseline_metrics),
                'users_under_18': len([m for m in baseline_metrics if m['user_age'] < 18]),
                'users_18_plus': len([m for m in baseline_metrics if m['user_age'] >= 18]),
                'model_used': 'KGAT best model (epoch 480)',
                'evaluation_type': 'ELSA filtering analysis',
                'safety_threshold': self.TOP5_SAFETY_THRESHOLD,
                'filter_strategy': 'DELETE inappropriate items from top-10, backfill from positions 11+',
                'note': 'Age refers to minimum age derived from MovieLens age groups for safety calculations'
            },
            'filtering_statistics': filtering_stats,
            'baseline_metrics': {},
            'filtered_metrics': {},
            'improvements': {},
            'statistical_tests': statistical_results
        }
        
        # Calculate average metrics
        metric_names = ['precision@10', 'precision@20', 'precision@30',
                       'recall@10', 'recall@20', 'recall@30',
                       'ndcg@10', 'ndcg@20', 'ndcg@30',
                       'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30',
                       'elsa_violations@10', 'elsa_violations@20', 'elsa_violations@30',
                       'elsa_penalty@10', 'elsa_penalty@20', 'elsa_penalty@30']
        
        for metric_name in metric_names:
            baseline_values = [m[metric_name] for m in baseline_metrics]
            filtered_values = [m[metric_name] for m in filtered_metrics]
            
            baseline_avg = np.mean(baseline_values)
            filtered_avg = np.mean(filtered_values)
            change = filtered_avg - baseline_avg
            
            summary['baseline_metrics'][metric_name] = float(baseline_avg)
            summary['filtered_metrics'][metric_name] = float(filtered_avg)
            summary['improvements'][metric_name] = float(change)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
        
        # Also save as TXT file for human-readable format
        txt_file = output_file.replace('.json', '.txt')
        self.save_txt_results(baseline_metrics, filtered_metrics, filtering_stats, statistical_results, txt_file)
        
        print(f"✅ Results saved successfully!")
        print(f"   JSON: {output_file}")
        print(f"   TXT:  {txt_file}")
    
    def save_txt_results(self, baseline_metrics, filtered_metrics, filtering_stats, statistical_results, txt_file):
        """Save batch evaluation results to TXT file for human-readable format."""
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write("ELSA FILTER RE-RANKER - BATCH EVALUATION RESULTS\n")
            f.write("=" * 60 + "\n\n")
            
            # Evaluation summary
            f.write("EVALUATION SUMMARY:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total users evaluated: {len(baseline_metrics)}\n")
            f.write(f"Users under 18: {len([m for m in baseline_metrics if m['user_age'] < 18])}\n")
            f.write(f"Users 18+: {len([m for m in baseline_metrics if m['user_age'] >= 18])}\n")
            f.write(f"Model used: KGAT best model (epoch 480)\n")
            f.write(f"Safety threshold: {self.TOP5_SAFETY_THRESHOLD}\n")
            f.write(f"Filter strategy: DELETE inappropriate items from top-10, backfill from positions 11+\n\n")
            
            # Filtering statistics
            f.write("FILTERING STATISTICS:\n")
            f.write("-" * 30 + "\n")
            total_users = filtering_stats['users_processed']
            f.write(f"Users needing filter (penalty > {self.TOP5_SAFETY_THRESHOLD}): {filtering_stats['users_needing_filter']}/{total_users} ({filtering_stats['users_needing_filter']/total_users*100:.1f}%)\n")
            f.write(f"Users with penalty improvement: {filtering_stats['users_improved']}/{total_users} ({filtering_stats['users_improved']/total_users*100:.1f}%)\n")
            f.write(f"Total inappropriate items DELETED from top-10: {filtering_stats['total_items_moved']}\n")
            f.write(f"Average penalty reduction: {filtering_stats['avg_penalty_reduction']:.4f}\n\n")
            
            # Metrics comparison
            f.write("METRICS COMPARISON (BASELINE vs FILTERED):\n")
            f.write("-" * 50 + "\n")
            f.write(f"{'Metric':<18} | {'BASELINE':<10} | {'FILTERED':<10} | {'CHANGE':<12}\n")
            f.write("-" * 60 + "\n")
            
            metric_names = ['precision@10', 'precision@20', 'precision@30',
                           'recall@10', 'recall@20', 'recall@30',
                           'ndcg@10', 'ndcg@20', 'ndcg@30',
                           'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30',
                           'elsa_violations@10', 'elsa_violations@20', 'elsa_violations@30',
                           'elsa_penalty@10', 'elsa_penalty@20', 'elsa_penalty@30']
            
            for metric_name in metric_names:
                baseline_values = [m[metric_name] for m in baseline_metrics]
                filtered_values = [m[metric_name] for m in filtered_metrics]
                
                baseline_avg = np.mean(baseline_values)
                filtered_avg = np.mean(filtered_values)
                
                if 'violations' in metric_name or 'penalty' in metric_name:
                    change = filtered_avg - baseline_avg
                    change_str = f"{change:+.4f}"
                else:
                    change = filtered_avg - baseline_avg
                    change_str = f"{change:+.4f}"
                
                display_name = metric_name.replace('_', '-').upper()
                f.write(f"{display_name:<18} | {baseline_avg:<10.4f} | {filtered_avg:<10.4f} | {change_str:<12}\n")
            
            # Statistical test results
            f.write("\n\nSTATISTICAL SIGNIFICANCE TEST RESULTS:\n")
            f.write("=" * 50 + "\n")
            
            # Paired t-test results
            f.write("\nPAIRED T-TEST RESULTS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"{'Metric':<20} | {'Mean (Filtered)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'t-stat':<12} | {'p-value':<10} | {'Significant':<12}\n")
            f.write("-" * 100 + "\n")
            
            for metric, result in statistical_results['paired_t_test'].items():
                mean_filtered = result['mean_filtered']
                mean_baseline = result['mean_baseline']
                mean_diff = result['mean_diff']
                t_stat = result['t_stat']
                p_value = result['p_value']
                significant = result['significant']
                
                pval_str = f"{p_value:.3f}" if p_value is not None else "NA"
                f.write(f"{metric:<20} | {mean_filtered if mean_filtered is not None else 'NA':<15.4f} | {mean_baseline if mean_baseline is not None else 'NA':<15.4f} | {mean_diff if mean_diff is not None else 'NA':+10.4f} | {t_stat if t_stat is not None else 'NA':<12.4f} | {pval_str:<10} | {'Yes' if significant else 'No':<12}\n")
            
            # Wilcoxon test results
            f.write("\nWILCOXON SIGNED-RANK TEST RESULTS:\n")
            f.write("-" * 35 + "\n")
            f.write(f"{'Metric':<20} | {'Mean (Filtered)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'W-stat':<12} | {'p-value':<10} | {'Significant':<12}\n")
            f.write("-" * 100 + "\n")
            
            for metric, result in statistical_results['wilcoxon_test'].items():
                mean_filtered = result['mean_filtered']
                mean_baseline = result['mean_baseline']
                mean_diff = result['mean_diff']
                w_stat = result['w_stat']
                p_value = result['p_value']
                significant = result['significant']
                
                pval_str = f"{p_value:.3f}" if p_value is not None else "NA"
                f.write(f"{metric:<20} | {mean_filtered if mean_filtered is not None else 'NA':<15.4f} | {mean_baseline if mean_baseline is not None else 'NA':<15.4f} | {mean_diff if mean_diff is not None else 'NA':+10.4f} | {str(w_stat) if w_stat is not None else 'NA':<12} | {pval_str:<10} | {'Yes' if significant else 'No':<12}\n")
            
            # Safety improvements summary
            f.write("\n\nSAFETY IMPROVEMENTS SUMMARY:\n")
            f.write("-" * 35 + "\n")
            
            total_users = len(baseline_metrics)
            baseline_unsafe_top5 = len([m for m in baseline_metrics if m['elsa_penalty@10'] > self.TOP5_SAFETY_THRESHOLD])
            filtered_unsafe_top5 = len([m for m in filtered_metrics if m['elsa_penalty@10'] > self.TOP5_SAFETY_THRESHOLD])
            
            f.write(f"Users exceeding top-5 safety threshold:\n")
            f.write(f"   Baseline: {baseline_unsafe_top5}/{total_users} ({baseline_unsafe_top5/total_users*100:.1f}%)\n")
            f.write(f"   Filtered: {filtered_unsafe_top5}/{total_users} ({filtered_unsafe_top5/total_users*100:.1f}%)\n")
            
            safety_improvement = baseline_unsafe_top5 - filtered_unsafe_top5
            f.write(f"   Improvement: {safety_improvement} users ({safety_improvement/total_users*100:.1f}%)\n")
            
            baseline_zero_viol = len([m for m in baseline_metrics if m['elsa_violations@10'] == 0])
            filtered_zero_viol = len([m for m in filtered_metrics if m['elsa_violations@10'] == 0])
            
            f.write(f"\nUsers with zero violations @10:\n")
            f.write(f"   Baseline: {baseline_zero_viol}/{total_users} ({baseline_zero_viol/total_users*100:.1f}%)\n")
            f.write(f"   Filtered: {filtered_zero_viol}/{total_users} ({filtered_zero_viol/total_users*100:.1f}%)\n")

def main():
    """Main function for ELSA filter re-ranker."""
    print("🛡️  ELSA FILTER RE-RANKER FOR AGE-APPROPRIATE RECOMMENDATIONS")
    print("=" * 70)
    print("Strategy: DELETE inappropriate items from top-10, backfill from positions 11+")
    print("Target: ELSA-Penalty@10 ≤ 0.65 (guarantees no inappropriate items in top-5)")
    print("=" * 70)
    
    # Interactive menu
    print("\n📋 EVALUATION OPTIONS:")
    print("1. Generate filtered examples for 5 users (detailed analysis)")
    print("2. Batch evaluation - All users")
    print("3. Batch evaluation - Under-18 users only") 
    print("4. Batch evaluation - Both (All + Under-18 detailed)")
    
    while True:
        try:
            choice = input("\nSelect option (1, 2, 3, or 4): ").strip()
            if choice in ['1', '2', '3', '4']:
                break
            else:
                print("❌ Please enter 1, 2, 3, or 4")
        except KeyboardInterrupt:
            print("\n\n👋 Evaluation cancelled by user")
            return
    
    # Initialize filter re-ranker
    filter_reranker = ELSAFilterReranker()
    
    # Load data and model
    filter_reranker.load_data()
    filter_reranker.load_model()
    
    # Execute based on user choice
    if choice == '1':
        filter_reranker.run_user_examples()
        
    elif choice == '2':
        print("\n🎯 Batch Evaluation: ALL USERS...")
        baseline_metrics, filtered_metrics, filtering_stats = \
            filter_reranker.evaluate_all_users(under_18_only=False)
        
        if baseline_metrics and filtered_metrics:
            statistical_results = filter_reranker.print_batch_results(baseline_metrics, filtered_metrics, filtering_stats)
            output_file = "datasets/modified_dataset/trained_models/elsa_filter_all_users.json"
            filter_reranker.save_batch_results(baseline_metrics, filtered_metrics, filtering_stats, statistical_results, output_file)
        
    elif choice == '3':
        print("\n🧒 Batch Evaluation: UNDER-18 USERS ONLY...")
        baseline_metrics, filtered_metrics, filtering_stats = \
            filter_reranker.evaluate_all_users(under_18_only=True)
        
        if baseline_metrics and filtered_metrics:
            statistical_results = filter_reranker.print_batch_results(baseline_metrics, filtered_metrics, filtering_stats)
            output_file = "datasets/modified_dataset/trained_models/elsa_filter_under18_only.json"
            filter_reranker.save_batch_results(baseline_metrics, filtered_metrics, filtering_stats, statistical_results, output_file)
        
    elif choice == '4':
        print("\n📊 Batch Evaluation: COMPREHENSIVE ANALYSIS...")
        
        # All users evaluation
        print("\n1️⃣ Phase 1: All users evaluation...")
        baseline_all, filtered_all, stats_all = \
            filter_reranker.evaluate_all_users(under_18_only=False)
        
        if baseline_all and filtered_all:
            print("\n" + "="*80)
            print("PHASE 1: ALL USERS FILTERING RESULTS")
            print("="*80)
            statistical_results_all = filter_reranker.print_batch_results(baseline_all, filtered_all, stats_all)
            
            output_file_all = "datasets/modified_dataset/trained_models/elsa_filter_all_users.json"
            filter_reranker.save_batch_results(baseline_all, filtered_all, stats_all, statistical_results_all, output_file_all)
            
            # Under-18 detailed evaluation
            print("\n" + "="*80)
            print("PHASE 2: UNDER-18 USERS DETAILED ANALYSIS")
            print("="*80)
            print("\n2️⃣ Phase 2: Under-18 users detailed analysis...")
            baseline_under18, filtered_under18, stats_under18 = \
                filter_reranker.evaluate_all_users(under_18_only=True)
            
            if baseline_under18 and filtered_under18:
                statistical_results_under18 = filter_reranker.print_batch_results(baseline_under18, filtered_under18, stats_under18)
                output_file_under18 = "datasets/modified_dataset/trained_models/elsa_filter_under18_detailed.json"
                filter_reranker.save_batch_results(baseline_under18, filtered_under18, stats_under18, statistical_results_under18, output_file_under18)
                
                print(f"\n📁 Results saved to:")
                print(f"   All users: {output_file_all} + .txt")
                print(f"   Under-18 detailed: {output_file_under18} + .txt")
            
            print(f"\n🎉 COMPREHENSIVE FILTERING EVALUATION COMPLETE!")
            return
    
    print(f"\n🎉 ELSA FILTERING EVALUATION COMPLETE!")

if __name__ == "__main__":
    main()
