#!/usr/bin/env python
"""
Batch Evaluation Script for KGAT Recommendation Methods
Evaluates Original KGAT vs Network-based Re-ranking across multiple users
Computes average Precision@30, Recall@30, Hits@30, NDCG@30 for statistical analysis
"""

import os
import sys
import torch
import numpy as np
import random
import logging
import argparse
from time import time
import pandas as pd
from collections import defaultdict
import json

# Add the current directory to the path to import modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Custom imports using importlib to avoid parser module conflicts
import importlib.util

# Load parser module
spec = importlib.util.spec_from_file_location("parser_kgat", "parser/parser_kgat.py")
parser_kgat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parser_kgat)

# Load data loader
spec = importlib.util.spec_from_file_location("loader_kgat", "data_loader/loader_kgat.py")
loader_kgat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader_kgat)

# Load model
spec = importlib.util.spec_from_file_location("KGAT", "model/KGAT.py")
KGAT_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(KGAT_module)

# Import user recommendations functions
spec = importlib.util.spec_from_file_location("user_recommendations", "user_recommendations.py")
user_rec_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(user_rec_module)

# Import network re-ranking functions
spec = importlib.util.spec_from_file_location("network_reranking", "network_reranking.py")
network_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(network_module)

def calculate_ndcg_at_k(recommended_items, relevant_items, k=30):
    """Calculate NDCG@K for a single user"""
    import math
    
    # Get top-k recommendations
    top_k_items = [item_id for item_id, _ in recommended_items[:k]]
    
    # Calculate DCG@K
    dcg = 0.0
    for i, item_id in enumerate(top_k_items):
        if item_id in relevant_items:
            # Relevance score is 1 for relevant items, 0 for non-relevant
            rel_score = 1.0
            # DCG formula: rel_score / log2(position + 1)
            dcg += rel_score / math.log2(i + 2)  # i+2 because position starts from 1
    
    # Calculate IDCG@K (ideal DCG)
    num_relevant = min(len(relevant_items), k)
    idcg = 0.0
    for i in range(num_relevant):
        idcg += 1.0 / math.log2(i + 2)
    
    # Calculate NDCG@K
    if idcg == 0:
        return 0.0
    else:
        return dcg / idcg

def evaluate_single_user(user_id, data, model, device, kg_data):
    """Evaluate all recommendation methods for a single user"""
    try:
        # Get user's test items
        test_items = user_rec_module.get_user_test_items(user_id, data)
        if not test_items:
            return None  # Skip users without test items
        
        test_set = set(test_items)
        
        # 1. Get original KGAT recommendations
        original_recommendations = user_rec_module.get_top_recommendations(
            model, user_id, data, device, top_k=30
        )
        
        if not original_recommendations:
            return None
        
        # 2. Build user knowledge graph for network-based re-ranking
        user_kg = network_module.UserKnowledgeGraph(user_id, data, kg_data)
        
        # 3. Network-based re-rankings
        degree_reranked = network_module.rerank_by_degree_impact(user_kg, original_recommendations)
        centrality_reranked = network_module.rerank_by_centrality_impact(user_kg, original_recommendations)
        
        # 4. Collect all rankings
        rankings_dict = {
            "Original": original_recommendations,
            "Degree": [(item_id, degree_score) for item_id, orig_score, degree_score, _, _ in degree_reranked],
            "Centrality": [(item_id, cent_score) for item_id, orig_score, cent_score, _, _, _ in centrality_reranked]
        }
        
        # 5. Evaluate each method
        results = {}
        for method, rankings in rankings_dict.items():
            top30_items = set([item_id for item_id, _ in rankings[:30]])
            hits = top30_items.intersection(test_set)
            
            precision_30 = len(hits) / 30
            recall_30 = len(hits) / len(test_set) if test_set else 0
            hits_30 = len(hits)
            ndcg_30 = calculate_ndcg_at_k(rankings, test_set, k=30)
            
            results[method] = {
                'precision_30': precision_30,
                'recall_30': recall_30,
                'hits_30': hits_30,
                'ndcg_30': ndcg_30,
                'num_test_items': len(test_set)
            }
        
        return results
        
    except Exception as e:
        print(f"  ⚠️  Error evaluating user {user_id}: {e}")
        return None

def batch_evaluate(data, model, device, kg_data, num_users=1000, min_interactions=0):
    """Evaluate recommendation methods across multiple random users"""
    
    print(f"\n🔍 BATCH EVALUATION SETUP")
    print("="*60)
    print(f"Target sample size: {num_users} users")
    if min_interactions > 0:
        print(f"Minimum interactions: {min_interactions}")
    else:
        print("Minimum interactions: None (all users with test items included)")
    
    # Find eligible users (users with test items)
    eligible_users = []
    
    print("🔎 Finding eligible users...")
    for user_id in data.test_user_dict.keys():
        # Check if user has test items
        test_items = user_rec_module.get_user_test_items(user_id, data)
        
        if test_items:
            if min_interactions > 0:
                train_items = user_rec_module.get_user_interaction_history(user_id, data)
                if len(train_items) >= min_interactions:
                    eligible_users.append(user_id)
            else:
                eligible_users.append(user_id)
    
    print(f"✅ Found {len(eligible_users)} eligible users")
    
    if len(eligible_users) == 0:
        print("❌ No eligible users found!")
        return None
    
    # Sample users randomly
    sample_size = min(num_users, len(eligible_users))
    sampled_users = random.sample(eligible_users, sample_size)
    
    print(f"📊 Evaluating {sample_size} randomly sampled users...")
    print("="*60)
    
    # Collect results
    all_results = defaultdict(list)
    successful_evaluations = 0
    
    start_time = time()
    
    for i, user_id in enumerate(sampled_users, 1):
        if i % 100 == 0 or i <= 10:
            elapsed = time() - start_time
            avg_time = elapsed / i
            eta = avg_time * (sample_size - i)
            print(f"  Progress: {i}/{sample_size} ({i/sample_size*100:.1f}%) - ETA: {eta:.1f}s")
        
        user_results = evaluate_single_user(user_id, data, model, device, kg_data)
        
        if user_results:
            successful_evaluations += 1
            for method, metrics in user_results.items():
                for metric_name, value in metrics.items():
                    all_results[f"{method}_{metric_name}"].append(value)
    
    total_time = time() - start_time
    print(f"✅ Completed evaluation in {total_time:.1f}s")
    print(f"📊 Successful evaluations: {successful_evaluations}/{sample_size} ({successful_evaluations/sample_size*100:.1f}%)")
    
    return all_results, successful_evaluations

def calculate_statistics(values):
    """Calculate comprehensive statistics for a list of values"""
    if not values:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0, 'median': 0, 'count': 0}
    
    values = np.array(values)
    return {
        'mean': np.mean(values),
        'std': np.std(values),
        'min': np.min(values),
        'max': np.max(values),
        'median': np.median(values),
        'count': len(values)
    }

def print_results_table(all_results, successful_evaluations):
    """Print comprehensive results table"""
    
    methods = ['Original', 'Degree', 'Centrality']
    metrics = ['precision_30', 'recall_30', 'hits_30', 'ndcg_30']
    
    print(f"\n📊 BATCH EVALUATION RESULTS")
    print("="*120)
    print(f"Sample size: {successful_evaluations} users")
    print("="*120)
    
    # Header
    print(f"{'Method':<12} {'Metric':<12} {'Mean':<8} {'Std':<8} {'Min':<8} {'Max':<8} {'Median':<8} {'Count':<8}")
    print("-"*120)
    
    # Results for each method and metric
    method_summaries = {}
    
    for method in methods:
        method_summaries[method] = {}
        
        for metric in metrics:
            key = f"{method}_{metric}"
            if key in all_results:
                stats = calculate_statistics(all_results[key])
                method_summaries[method][metric] = stats
                
                print(f"{method:<12} {metric:<12} {stats['mean']:<8.4f} {stats['std']:<8.4f} "
                      f"{stats['min']:<8.4f} {stats['max']:<8.4f} {stats['median']:<8.4f} {stats['count']:<8}")
            else:
                print(f"{method:<12} {metric:<12} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'N/A':<8} {'0':<8}")
        
        print("-"*120)
    
    # Summary comparison
    print(f"\n🎯 METHOD COMPARISON SUMMARY")
    print("="*80)
    
    for metric in metrics:
        print(f"\n📈 {metric.upper().replace('_', '@')}:")
        print(f"{'Method':<15} {'Mean ± Std':<20} {'Improvement vs Original':<25}")
        print("-"*60)
        
        original_mean = method_summaries['Original'].get(metric, {}).get('mean', 0)
        
        for method in methods:
            if metric in method_summaries[method]:
                stats = method_summaries[method][metric]
                mean_std = f"{stats['mean']:.4f} ± {stats['std']:.4f}"
                
                if method == 'Original':
                    improvement = "baseline"
                else:
                    if original_mean > 0:
                        pct_change = ((stats['mean'] - original_mean) / original_mean) * 100
                        improvement = f"{pct_change:+.2f}%"
                    else:
                        improvement = "N/A"
                
                print(f"{method:<15} {mean_std:<20} {improvement:<25}")
    
    return method_summaries

def save_results_to_csv(all_results, successful_evaluations, output_file):
    """Save detailed results to CSV file"""
    
    # Prepare data for CSV
    csv_data = []
    methods = ['Original', 'Degree', 'Centrality']
    metrics = ['precision_30', 'recall_30', 'hits_30', 'ndcg_30', 'num_test_items']
    
    # Find maximum number of users (should be same for all)
    max_users = max(len(all_results[f"{methods[0]}_{metrics[0]}"]), successful_evaluations)
    
    for i in range(max_users):
        row = {'user_index': i}
        
        for method in methods:
            for metric in metrics:
                key = f"{method}_{metric}"
                if key in all_results and i < len(all_results[key]):
                    row[f"{method}_{metric}"] = all_results[key][i]
                else:
                    row[f"{method}_{metric}"] = None
        
        csv_data.append(row)
    
    # Create DataFrame and save
    df = pd.DataFrame(csv_data)
    df.to_csv(output_file, index=False)
    print(f"\n💾 Detailed results saved to: {output_file}")
    print(f"   📁 Columns: {list(df.columns)}")
    print(f"   📊 Rows: {len(df)}")

def main():
    # Parse KGAT arguments first
    kgat_args = parser_kgat.parse_kgat_args()
    
    # Parse additional batch evaluation arguments
    parser = argparse.ArgumentParser(description='Batch evaluation of KGAT recommendation methods')
    parser.add_argument('--num_users', type=int, default=1000, 
                        help='Number of random users to evaluate (default: 1000)')
    parser.add_argument('--min_interactions', type=int, default=0,
                        help='Minimum number of training interactions required (default: 0 - no minimum)')
    parser.add_argument('--output_csv', type=str, default='batch_evaluation_results.csv',
                        help='Output CSV file for detailed results (default: batch_evaluation_results.csv)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    
    # Parse only known batch args, ignore KGAT args that were already parsed
    batch_args, unknown = parser.parse_known_args()
    
    # Set seeds for reproducibility
    random.seed(batch_args.seed)
    np.random.seed(batch_args.seed)
    torch.manual_seed(batch_args.seed)
    
    print(f"🚀 KGAT BATCH EVALUATION SCRIPT")
    print("="*60)
    print(f"📊 Configuration:")
    print(f"  • Target users: {batch_args.num_users}")
    print(f"  • Min interactions: {batch_args.min_interactions}")
    print(f"  • Random seed: {batch_args.seed}")
    print(f"  • Output file: {batch_args.output_csv}")
    print(f"  • Dataset: {kgat_args.data_name}")
    
    # Set device
    print(f"\n🔍 Checking device availability...")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(f"💻 Using CPU")
    
    # Set up logging to reduce noise
    logging.basicConfig(level=logging.ERROR)
    logger = logging.getLogger()
    
    # Load data
    print(f"📂 Loading data...")
    data = loader_kgat.DataLoaderKGAT(kgat_args, logging=logger)
    print(f"✅ Data loaded: {data.n_users} users, {data.n_items} items, {data.n_entities} entities")
    
    # Initialize model
    print(f"🧠 Initializing model...")
    model = KGAT_module.KGAT(kgat_args, data.n_users, data.n_entities, data.n_relations)
    
    # Load pretrained embeddings if specified
    if kgat_args.use_pretrain == 1:
        print(f"📥 Loading pretrained embeddings...")
        pretrain_path = os.path.join(kgat_args.pretrain_embedding_dir, kgat_args.data_name, 'mf.npz')
        try:
            pretrain_data = np.load(pretrain_path)
            model.entity_user_embed.weight.data[:data.n_users] = torch.tensor(pretrain_data['user_embed'])
            model.entity_user_embed.weight.data[data.n_users:data.n_users + data.n_items] = torch.tensor(pretrain_data['item_embed'])
            print(f"✅ Pretrained embeddings loaded successfully!")
        except Exception as e:
            print(f"⚠️  Warning: Could not load pretrained embeddings: {e}")
    
    model = model.to(device)
    
    # Load trained model weights
    print(f"📥 Loading trained KGAT model...")
    model_path = os.path.join(kgat_args.pretrain_model_path, 'model_epoch60.pth')
    try:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Successfully loaded trained model from epoch {checkpoint['epoch']}")
    except Exception as e:
        print(f"❌ ERROR: Failed to load trained model from {model_path}")
        print(f"    Error: {e}")
        return
    
    # Load knowledge graph
    print(f"🕸️  Loading knowledge graph...")
    kg_data_path = os.path.join('datasets', kgat_args.data_name)
    kg_data = network_module.load_knowledge_graph(kg_data_path)
    print(f"✅ Knowledge graph loaded: {len(kg_data)} triples")
    
    # Run batch evaluation
    all_results, successful_evaluations = batch_evaluate(
        data, model, device, kg_data, 
        num_users=batch_args.num_users, 
        min_interactions=batch_args.min_interactions
    )
    
    if all_results is None:
        print("❌ Batch evaluation failed!")
        return
    
    # Print results
    method_summaries = print_results_table(all_results, successful_evaluations)
    
    # Save to CSV
    save_results_to_csv(all_results, successful_evaluations, batch_args.output_csv)
    
    # Final summary
    print(f"\n🎉 BATCH EVALUATION COMPLETE!")
    print("="*60)
    print(f"📊 Key Findings:")
    
    # Find best performing method for each metric
    metrics = ['precision_30', 'recall_30', 'hits_30', 'ndcg_30']
    for metric in metrics:
        best_method = None
        best_score = -1
        
        for method in ['Original', 'Degree', 'Centrality']:
            if metric in method_summaries.get(method, {}):
                score = method_summaries[method][metric]['mean']
                if score > best_score:
                    best_score = score
                    best_method = method
        
        if best_method:
            print(f"  🏆 Best {metric.replace('_', '@').upper()}: {best_method} ({best_score:.4f})")
    
    print(f"\n📈 Statistical Significance:")
    print(f"  • Sample size: {successful_evaluations} users")
    print(f"  • Random seed: {batch_args.seed} (reproducible)")
    print(f"  • Confidence: Results based on real test set evaluation")
    
    print(f"\n💾 Data saved to: {batch_args.output_csv}")
    print("="*60)

if __name__ == '__main__':
    main()
