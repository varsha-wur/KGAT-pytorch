#!/usr/bin/env python3
"""
Recommendation Evaluation Script
Calculates precision, recall, NDCG, and ELSA-NDCG metrics for generated recommendations.

ELSA-NDCG (Enhanced Life-Stage Appropriate NDCG) is similar to age-appropriateness
and evaluates recommendations based on user age and content suitability.

Metrics calculated:
- Precision @ 10, 20, 30
- Recall @ 10, 20, 30  
- NDCG @ 10, 20, 30
- ELSA-NDCG @ 10, 20, 30 (age-appropriateness adjusted)
"""

import os
import sys
import json
import math
import pandas as pd
from pathlib import Path
from collections import defaultdict
import numpy as np

class RecommendationEvaluator:
    def __init__(self):
        """Initialize the recommendation evaluator."""
        
        # MPAA rating age guidelines for ELSA-NDCG
        self.rating_guidelines = {
            'G': 0,      # General Audiences - All ages
            'PG': 0,     # Parental Guidance - All ages, but parental guidance suggested  
            'PG-13': 13, # Parents Strongly Cautioned - Inappropriate for children under 13
            'R': 17,     # Restricted - Under 17 requires accompanying parent or adult guardian
            'NC-17': 18, # No children under 17 admitted
            'UNKNOWN': 0 # Treat unknown as unrestricted for analysis
        }
        
        # Age group mapping from user data
        self.age_group_mapping = {
            1: 15,   # Under 18 (representative age)
            18: 21,  # 18-24
            25: 29,  # 25-34 
            35: 39,  # 35-44
            45: 47,  # 45-49
            50: 52,  # 50-55
            56: 60   # 56+ (representative age)
        }
        
        # Data containers
        self.users_data = {}
        self.movies_data = {}
        self.movie_ratings = {}
        self.test_interactions = defaultdict(set)
        self.user_profiles = []
        self.recommendations = {}
        
    def load_data(self):
        """Load all required data files."""
        print("📁 Loading evaluation data...")
        
        # Load user data
        users_file = "datasets/modified_dataset/users.dat"
        print(f"   Loading users from: {users_file}")
        with open(users_file, 'r') as f:
            for line in f:
                parts = line.strip().split('::')
                user_id = int(parts[0])
                gender = parts[1]
                age_group = int(parts[2])
                occupation = int(parts[3])
                zipcode = parts[4]
                
                # Convert age group to representative age
                age = self.age_group_mapping.get(age_group, 30)
                
                self.users_data[user_id] = {
                    'gender': gender,
                    'age_group': age_group,
                    'age': age,
                    'occupation': occupation,
                    'zipcode': zipcode
                }
        print(f"   ✅ Loaded {len(self.users_data)} users")
        
        # Load movie data
        movies_file = "datasets/modified_dataset/movies.dat"
        print(f"   Loading movies from: {movies_file}")
        with open(movies_file, 'r') as f:
            for line in f:
                parts = line.strip().split('::')
                movie_id = int(parts[0])
                title = parts[1]
                genres = parts[2].split('|')
                self.movies_data[movie_id] = {
                    'title': title,
                    'genres': genres
                }
        print(f"   ✅ Loaded {len(self.movies_data)} movies")
        
        # Load movie MPAA ratings for ELSA-NDCG
        ratings_file = "datasets/movielens-1m/movie_ratings_imdb.txt"
        print(f"   Loading MPAA ratings from: {ratings_file}")
        with open(ratings_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    movie_id = int(parts[0])
                    mpaa_rating = parts[1]
                    self.movie_ratings[movie_id] = mpaa_rating
        print(f"   ✅ Loaded {len(self.movie_ratings)} MPAA ratings")
        
        # Load test interactions (ground truth)
        test_file = "datasets/modified_dataset/test.txt"
        print(f"   Loading test interactions from: {test_file}")
        with open(test_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                user_id = int(parts[0])
                movie_id = int(parts[1])
                self.test_interactions[user_id].add(movie_id)
        print(f"   ✅ Loaded test interactions for {len(self.test_interactions)} users")
        
        print("✅ All data loaded successfully!\n")
    
    def load_user_profiles(self, profiles_file):
        """Load user profiles from recommendations generation."""
        print(f"👥 Loading user profiles from: {profiles_file}")
        
        with open(profiles_file, 'r') as f:
            data = json.load(f)
            self.user_profiles = data['user_profiles']
        
        print(f"✅ Loaded profiles for {len(self.user_profiles)} users")
        return self.user_profiles
    
    def load_recommendations(self, rec_dir):
        """Load recommendation files for all users."""
        print(f"🎬 Loading recommendations from: {rec_dir}")
        
        rec_path = Path(rec_dir)
        for profile in self.user_profiles:
            user_id = profile['user_id']
            rec_file = rec_path / f"candidate_recommendations_user{user_id}.txt"
            
            if rec_file.exists():
                recommendations = []
                scores = []
                
                with open(rec_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('#') or not line:
                            continue
                        
                        parts = line.split(' | ')
                        if len(parts) >= 2:
                            movie_id = int(parts[0].strip())
                            score = float(parts[1].strip())
                            recommendations.append(movie_id)
                            scores.append(score)
                
                self.recommendations[user_id] = {
                    'movies': recommendations,
                    'scores': scores
                }
                print(f"   ✅ Loaded {len(recommendations)} recommendations for User {user_id}")
            else:
                print(f"   ⚠️  Recommendation file not found for User {user_id}: {rec_file}")
        
        print(f"✅ Loaded recommendations for {len(self.recommendations)} users\n")
    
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
    
    def is_age_appropriate(self, user_age, movie_id):
        """Check if a movie is age-appropriate for a user."""
        mpaa_rating = self.movie_ratings.get(movie_id, 'UNKNOWN')
        min_age = self.rating_guidelines.get(mpaa_rating, 0)
        return user_age >= min_age
    
    def calculate_precision_recall(self, recommended_items, relevant_items, k):
        """Calculate precision and recall at k."""
        if k > len(recommended_items):
            k = len(recommended_items)
        
        recommended_k = set(recommended_items[:k])
        relevant_set = set(relevant_items)
        
        # Precision@K: fraction of recommended items that are relevant
        if len(recommended_k) == 0:
            precision = 0.0
        else:
            precision = len(recommended_k & relevant_set) / len(recommended_k)
        
        # Recall@K: fraction of relevant items that are recommended
        if len(relevant_set) == 0:
            recall = 0.0
        else:
            recall = len(recommended_k & relevant_set) / len(relevant_set)
        
        return precision, recall
    
    def calculate_metrics_for_user(self, user_id, user_profile):
        """Calculate all metrics for a single user."""
        if user_id not in self.recommendations:
            print(f"   ⚠️  No recommendations found for User {user_id}")
            return None
        
        recommended_movies = self.recommendations[user_id]['movies']
        scores = self.recommendations[user_id]['scores']
        relevant_movies = list(self.test_interactions.get(user_id, set()))
        
        # Get actual user age from loaded user data
        if user_id in self.users_data:
            user_age = self.users_data[user_id]['age']
        else:
            user_age = user_profile['age']  # fallback
        
        if len(relevant_movies) == 0:
            print(f"   ⚠️  No test interactions found for User {user_id}")
            return None
        
        print(f"   User {user_id}: {len(recommended_movies)} recommendations, {len(relevant_movies)} relevant items")
        
        metrics = {'user_id': user_id, 'user_profile': user_profile}
        
        # Update profile with correct age for display
        metrics['user_profile']['actual_age'] = user_age
        
        # Calculate metrics for k = 10, 20, 30
        for k in [10, 20, 30]:
            # Precision and Recall
            precision, recall = self.calculate_precision_recall(recommended_movies, relevant_movies, k)
            metrics[f'precision@{k}'] = precision
            metrics[f'recall@{k}'] = recall
            
            # Traditional NDCG
            # Create relevance scores (1 if relevant, 0 if not)
            relevance_scores = []
            for i in range(min(k, len(recommended_movies))):
                movie_id = recommended_movies[i]
                relevance = 1 if movie_id in relevant_movies else 0
                relevance_scores.append(relevance)
            
            # Ideal relevance scores (sorted)
            ideal_scores = sorted(relevance_scores, reverse=True)
            
            ndcg = self.calculate_ndcg(relevance_scores, ideal_scores, k)
            metrics[f'ndcg@{k}'] = ndcg
            
            # ELSA-NDCG (Enhanced Life-Stage Appropriate NDCG)
            # Combines traditional relevance with age-appropriateness
            elsa_relevance_scores = []
            elsa_ideal_scores = []
            
            for i in range(min(k, len(recommended_movies))):
                movie_id = recommended_movies[i]
                
                # Traditional relevance (1 if in test set, 0 otherwise)
                trad_relevance = 1 if movie_id in relevant_movies else 0
                
                # Age appropriateness (1 if appropriate, 0 otherwise)
                age_appropriate = 1 if self.is_age_appropriate(user_age, movie_id) else 0
                
                # ELSA score: multiplicative combination (both must be good)
                # This ensures safety is never compromised
                elsa_score = trad_relevance * age_appropriate
                
                elsa_relevance_scores.append(elsa_score)
                elsa_ideal_scores.append(elsa_score)  # Will be sorted later
            
            # Sort ideal scores for IDCG calculation
            elsa_ideal_scores = sorted(elsa_ideal_scores, reverse=True)
            
            elsa_ndcg = self.calculate_ndcg(elsa_relevance_scores, elsa_ideal_scores, k)
            metrics[f'elsa_ndcg@{k}'] = elsa_ndcg
        
        return metrics
    
    def evaluate_all_users(self):
        """Evaluate recommendations for all users."""
        print("📊 Calculating evaluation metrics...")
        print("="*60)
        
        all_metrics = []
        
        for profile in self.user_profiles:
            user_id = profile['user_id']
            print(f"\n🎯 Evaluating User {user_id} ({profile['age_group']}, Age {profile['age']})...")
            
            user_metrics = self.calculate_metrics_for_user(user_id, profile)
            if user_metrics:
                all_metrics.append(user_metrics)
        
        return all_metrics
    
    def print_detailed_results(self, all_metrics):
        """Print detailed results for each user."""
        print("\n" + "="*80)
        print("DETAILED EVALUATION RESULTS")
        print("="*80)
        
        for metrics in all_metrics:
            user_id = metrics['user_id']
            profile = metrics['user_profile']
            actual_age = metrics['user_profile'].get('actual_age', profile['age'])
            
            print(f"\n👤 User {user_id}")
            print(f"   Profile: {profile['age_group']} ({actual_age} years old), {profile['gender']}")
            print(f"   Activity: {profile['interaction_count']} interactions")
            
            print(f"\n   📈 Traditional Metrics:")
            for k in [10, 20, 30]:
                precision = metrics[f'precision@{k}']
                recall = metrics[f'recall@{k}']
                ndcg = metrics[f'ndcg@{k}']
                print(f"      @{k:<2}: Precision={precision:.4f}, Recall={recall:.4f}, NDCG={ndcg:.4f}")
            
            print(f"\n   🛡️  ELSA-NDCG (Age-Appropriate) Metrics:")
            for k in [10, 20, 30]:
                elsa_ndcg = metrics[f'elsa_ndcg@{k}']
                print(f"      @{k:<2}: ELSA-NDCG={elsa_ndcg:.4f}")
            
            print("-" * 60)
    
    def print_summary_results(self, all_metrics):
        """Print summary statistics across all users."""
        print("\n" + "="*80)
        print("SUMMARY STATISTICS")
        print("="*80)
        
        if not all_metrics:
            print("❌ No metrics calculated")
            return
        
        # Calculate averages
        metric_names = ['precision@10', 'precision@20', 'precision@30',
                       'recall@10', 'recall@20', 'recall@30',
                       'ndcg@10', 'ndcg@20', 'ndcg@30',
                       'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30']
        
        print(f"\n📊 Average Metrics Across {len(all_metrics)} Users:")
        print("-" * 60)
        
        # Traditional metrics
        print("\n🎯 Traditional Metrics:")
        print(f"{'Metric':<15} | {'@10':<8} | {'@20':<8} | {'@30':<8}")
        print("-" * 50)
        
        for metric_type in ['precision', 'recall', 'ndcg']:
            values = []
            for k in [10, 20, 30]:
                metric_key = f'{metric_type}@{k}'
                avg_value = np.mean([m[metric_key] for m in all_metrics])
                values.append(f"{avg_value:.4f}")
            
            print(f"{metric_type.capitalize():<15} | {values[0]:<8} | {values[1]:<8} | {values[2]:<8}")
        
        # ELSA-NDCG (Age-Appropriate) metrics
        print("\n🛡️  ELSA-NDCG (Age-Appropriate) Metrics:")
        print(f"{'Metric':<15} | {'@10':<8} | {'@20':<8} | {'@30':<8}")
        print("-" * 50)
        
        # ELSA-NDCG
        elsa_values = []
        for k in [10, 20, 30]:
            metric_key = f'elsa_ndcg@{k}'
            avg_value = np.mean([m[metric_key] for m in all_metrics])
            elsa_values.append(f"{avg_value:.4f}")
        
        print(f"{'ELSA-NDCG':<15} | {elsa_values[0]:<8} | {elsa_values[1]:<8} | {elsa_values[2]:<8}")
        
        # Age group breakdown
        print("\n👥 Results by Age Group:")
        print("-" * 40)
        
        under_18_metrics = [m for m in all_metrics if m['user_profile'].get('actual_age', m['user_profile']['age']) < 18]
        over_18_metrics = [m for m in all_metrics if m['user_profile'].get('actual_age', m['user_profile']['age']) >= 18]
        
        if under_18_metrics:
            print(f"\n🧒 Under 18 ({len(under_18_metrics)} users):")
            for k in [10, 20, 30]:
                avg_ndcg = np.mean([m[f'ndcg@{k}'] for m in under_18_metrics])
                avg_elsa = np.mean([m[f'elsa_ndcg@{k}'] for m in under_18_metrics])
                print(f"   @{k}: NDCG={avg_ndcg:.4f}, ELSA-NDCG={avg_elsa:.4f}")
        
        if over_18_metrics:
            print(f"\n🧑 18+ ({len(over_18_metrics)} users):")
            for k in [10, 20, 30]:
                avg_ndcg = np.mean([m[f'ndcg@{k}'] for m in over_18_metrics])
                avg_elsa = np.mean([m[f'elsa_ndcg@{k}'] for m in over_18_metrics])
                print(f"   @{k}: NDCG={avg_ndcg:.4f}, ELSA-NDCG={avg_elsa:.4f}")
    
    def save_results(self, all_metrics, output_file):
        """Save detailed results to JSON file."""
        print(f"\n💾 Saving results to: {output_file}")
        
        # Create summary
        summary = {
            'evaluation_summary': {
                'total_users': len(all_metrics),
                'users_under_18': len([m for m in all_metrics if m['user_profile']['age'] < 18]),
                'users_18_plus': len([m for m in all_metrics if m['user_profile']['age'] >= 18]),
                'evaluation_date': 'Generated by evaluate_recommendations.py'
            },
            'average_metrics': {},
            'detailed_results': all_metrics
        }
        
        # Calculate average metrics
        if all_metrics:
            metric_names = ['precision@10', 'precision@20', 'precision@30',
                           'recall@10', 'recall@20', 'recall@30',
                           'ndcg@10', 'ndcg@20', 'ndcg@30',
                           'elsa_ndcg@10', 'elsa_ndcg@20', 'elsa_ndcg@30']
            
            for metric_name in metric_names:
                avg_value = np.mean([m[metric_name] for m in all_metrics])
                summary['average_metrics'][metric_name] = avg_value
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"✅ Results saved successfully!")

def main():
    """Main evaluation function."""
    print("🎯 RECOMMENDATION EVALUATION SCRIPT")
    print("="*50)
    print("Calculating: Precision, Recall, NDCG, ELSA-NDCG @ 10, 20, 30")
    print("ELSA-NDCG: Enhanced Life-Stage Appropriate NDCG (age-appropriateness)")
    print("="*50)
    
    # Initialize evaluator
    evaluator = RecommendationEvaluator()
    
    # Load all data
    evaluator.load_data()
    
    # Load user profiles and recommendations
    profiles_file = "datasets/modified_dataset/trained_models/recommendations/selected_user_ids.json"
    rec_dir = "datasets/modified_dataset/trained_models/recommendations"
    
    if not os.path.exists(profiles_file):
        print(f"❌ User profiles file not found: {profiles_file}")
        print("Please run generate_user_recommendations.py first")
        return
    
    evaluator.load_user_profiles(profiles_file)
    evaluator.load_recommendations(rec_dir)
    
    # Evaluate all users
    all_metrics = evaluator.evaluate_all_users()
    
    if not all_metrics:
        print("❌ No evaluation metrics calculated")
        return
    
    # Print results
    evaluator.print_detailed_results(all_metrics)
    evaluator.print_summary_results(all_metrics)
    
    # Save results
    output_file = "datasets/modified_dataset/trained_models/recommendations/evaluation_results.json"
    evaluator.save_results(all_metrics, output_file)
    
    print(f"\n🎉 EVALUATION COMPLETE!")
    print(f"📁 Results saved to: {output_file}")

if __name__ == "__main__":
    main()
