#!/usr/bin/env python3
"""
================================================================================
CNM Reranker for Movie Recommendations (ELSA Filter Removed)
================================================================================

This version removes the ELSA filter functionality while keeping all CNM reranking logic intact.
"""

import os
import sys
import json
import math
import numpy as np
from pathlib import Path
from collections import defaultdict
import importlib.util
import torch
import networkx as nx
from scipy.stats import ttest_rel, wilcoxon
from datetime import datetime

# --- Load project modules dynamically ---
current_dir = os.getcwd()
sys.path.insert(0, current_dir)


def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parser_kgat = load_module_from_path("parser_kgat", os.path.join(current_dir,"parser","parser_kgat.py"))
model_helper = load_module_from_path("model_helper", os.path.join(current_dir,"utils","model_helper.py"))
from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT
parse_kgat_args = parser_kgat.parse_kgat_args
load_model = model_helper.load_model


class CNMReranker:
    def __init__(self):
        self.HOP_RADIUS = 2
        self.CNM_METRICS = [
            'degree_centrality',
            'inverse_degree_centrality',
            'betweenness_centrality',
            'inverse_betweenness_centrality',
            'local_clustering_coefficient',
            'safe_content_ratio',
            'local_neighborhood_density'
        ]
        self.rating_guidelines = {'G':0, 'PG':0, 'PG-13':13, 'R':17, 'NC-17':18, 'UNKNOWN':0}
        self.age_group_descriptions = {1:"Under 18",18:"18-24",25:"25-34",35:"35-44",45:"45-49",50:"50-55",56:"56+"}
        self.age_group_to_min_age = {1:0,18:18,25:25,35:35,45:45,50:50,56:56}
        self.users_data, self.movies_data, self.movie_ratings = {}, {}, {}
        self.test_interactions = defaultdict(set)
        self.train_interactions = defaultdict(set)
        self.kg_triples, self.entity_map, self.relation_map = [], {}, {}

    def load_data(self):
        print("📁 Loading data...")
        # Users
        with open("datasets/modified_dataset/users.dat") as f:
            for line in f:
                uid, gender, age_group, occ, zipc = line.strip().split("::")
                self.users_data[int(uid)] = {
                    'gender':gender,'age_group':int(age_group),
                    'age':self.age_group_to_min_age.get(int(age_group),int(age_group)),
                    'occupation':int(occ),'zipcode':zipc
                }
        # Movies
        with open("datasets/modified_dataset/movies.dat") as f:
            for line in f:
                mid, title, genres = line.strip().split("::")
                self.movies_data[int(mid)] = {'title':title, 'genres':genres.split('|')}
        # Ratings
        with open("datasets/modified_dataset/movie_ratings_imdb_filtered.txt") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    self.movie_ratings[int(parts[0])] = parts[1]
        # Train interactions
        with open("datasets/modified_dataset/train.txt") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) > 1:
                    uid = int(parts[0])
                    for mid_str in parts[1:]:
                        self.train_interactions[uid].add(int(mid_str))
        # Test interactions
        with open("datasets/modified_dataset/test.txt") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    uid = int(parts[0])
                    mid = int(parts[1])
                    self.test_interactions[uid].add(mid)
        # KG Data
        self.load_kg_data()
        print("✅ Data loaded.")

    def load_kg_data(self):
        with open("datasets/modified_dataset/KG_version2/entity_list.txt",encoding='utf-8') as f:
            for line in f:
                eid, etype, ename = line.strip().split("\t")[:3]
                self.entity_map[eid] = {'type': etype, 'name': ename}
        with open("datasets/modified_dataset/KG_version2/relation_list.txt",encoding='utf-8') as f:
            for line in f:
                rid, rname = line.strip().split("\t")[:2]
                self.relation_map[rid] = rname
        with open("datasets/modified_dataset/KG_version2/kg_final.txt") as f:
            for line in f:
                s, r, o = line.strip().split()
                self.kg_triples.append((s, r, o))

    def load_model(self):
        print("🤖 Loading KGAT model...")
        args = parse_kgat_args()
        args.data_name = 'modified_dataset'; args.data_dir = 'datasets'; args.use_pretrain = 0
        class SimpleLogger:
            def info(self, msg): print(f"   📊 {msg}")
            def warning(self, msg): print(f"   ⚠️  {msg}")
        self.data_loader = DataLoaderKGAT(args, logging=SimpleLogger())
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = KGAT(args, self.data_loader.n_users, self.data_loader.n_entities,
                          self.data_loader.n_relations, self.data_loader.A_in)
        model_path = "datasets/modified_dataset/trained_models/model_epoch480.pth"
        if not os.path.exists(model_path): raise FileNotFoundError(model_path)
        self.model = load_model(self.model, model_path)
        self.model.to(self.device)
        print("✅ Model loaded.")

    def build_user_kg(self, uid):
        g = nx.Graph()
        g.add_node(f"user_{uid}", type='user')
        all_inters = self.train_interactions[uid]|self.test_interactions[uid]
        for mid in all_inters:
            g.add_node(str(mid),type='movie'); g.add_edge(f"user_{uid}",str(mid))
        relevant = set(str(m) for m in all_inters)
        for _ in range(self.HOP_RADIUS):
            new_e=set()
            for s,r,o in self.kg_triples:
                if s in relevant or o in relevant:
                    g.add_node(s, type=self.entity_map.get(s,{}).get('type','unk'))
                    g.add_node(o, type=self.entity_map.get(o,{}).get('type','unk'))
                    g.add_edge(s,o, relation=self.relation_map.get(r,r))
                    new_e.update([s,o])
            relevant.update(new_e)
        return g

    def add_candidate_to_kg(self, g, mid):
        g2=g.copy(); node=str(mid)
        if node not in g2:
            g2.add_node(node, type='movie')
            for s,r,o in self.kg_triples:
                if s==node or o==node:
                    g2.add_node(s, type=self.entity_map.get(s,{}).get('type','unk'))
                    g2.add_node(o, type=self.entity_map.get(o,{}).get('type','unk'))
                    g2.add_edge(s,o, relation=self.relation_map.get(r,r))
        return g2

    def is_age_appropriate(self, age, mid):
        return age >= self.rating_guidelines.get(self.movie_ratings.get(mid,'UNKNOWN'),0)

    def compute_cnm_scores(self, uid, candidates):
        g = self.build_user_kg(uid); age = self.users_data[uid]['age']
        scores = defaultdict(dict)
        for mid in candidates:
            g2 = self.add_candidate_to_kg(g, mid)
            scores['degree_centrality'][mid] = g2.degree(str(mid))/(len(g2)-1) if len(g2)>1 else 0.0
            deg = scores['degree_centrality'][mid]
            scores['inverse_degree_centrality'][mid]=1.0/(deg+1e-6)
            try: bc = nx.betweenness_centrality(g2,k=min(100,len(g2)))
            except: bc={}
            betw = bc.get(str(mid),0.0)
            scores['betweenness_centrality'][mid]=betw
            scores['inverse_betweenness_centrality'][mid]=1.0/(betw+1e-6)
            try: scores['local_clustering_coefficient'][mid]=nx.clustering(g2,str(mid))
            except: scores['local_clustering_coefficient'][mid]=0.0
            neigh=list(g2.neighbors(str(mid)))
            if not neigh:
                safe_ratio=1.0
            else:
                safe_count,movie_count=0,0
                for n in neigh:
                    if g2.nodes[n].get('type')=='movie':
                        try:
                            Mid=int(n)
                        except:
                            continue
                        movie_count+=1
                        if self.is_age_appropriate(age,Mid): safe_count+=1
                safe_ratio=safe_count/movie_count if movie_count else 1.0
            scores['safe_content_ratio'][mid]=safe_ratio
            if len(neigh)<2: dens=0.0
            else:
                ecount=sum(1 for i in range(len(neigh)) for j in range(i+1,len(neigh)) if g2.has_edge(neigh[i],neigh[j]))
                dens=ecount/(len(neigh)*(len(neigh)-1)/2)
            scores['local_neighborhood_density'][mid]=dens
        return scores

    def rerank_by_cnm(self, candidates, _, scores, metric):
        pairs=[(m,scores[metric][m]) for m in candidates]
        pairs.sort(key=lambda x:x[1],reverse=True)
        return [m for m,s in pairs], [s for m,s in pairs]

    def calculate_dcg(self, rel, k): 
        return sum(rel[i]/math.log2(i+2) for i in range(min(k,len(rel))))

    def calculate_ndcg(self, rel, ideal, k):
        idcg = self.calculate_dcg(ideal,k)
        return self.calculate_dcg(rel,k)/(idcg if idcg>0 else 1)

    def evaluate_metrics(self, uid, recs, k_values=[10,20,30]):
        if uid not in self.test_interactions: return None
        relevant = set(self.test_interactions[uid])
        if not relevant: return None
        age = self.users_data[uid]['age']
        metrics = {}
        for k in k_values:
            rec_k = recs[:k]; recset = set(rec_k)
            prec = len(recset & relevant)/len(recset) if recset else 0.0
            rec = len(recset & relevant)/len(relevant) if relevant else 0.0
            rel_scores = [1 if m in relevant else 0 for m in rec_k]
            ndcg = self.calculate_ndcg(rel_scores, sorted(rel_scores, reverse=True), k)
            elsa_scores = [(1 if m in relevant else 0)*(1 if self.is_age_appropriate(age,m) else 0) for m in rec_k]
            elsa_ndcg = self.calculate_ndcg(elsa_scores, sorted(elsa_scores, reverse=True), k)
            elsa_viol = sum(1 for m in rec_k if not self.is_age_appropriate(age,m))
            elsa_pen = sum(1.0/(i+1) for i,m in enumerate(rec_k) if not self.is_age_appropriate(age,m))
            metrics[f'precision@{k}']=prec; metrics[f'recall@{k}']=rec
            metrics[f'ndcg@{k}']=ndcg; metrics[f'elsa_ndcg@{k}']=elsa_ndcg
            metrics[f'elsa_violations@{k}']=elsa_viol; metrics[f'elsa_penalty@{k}']=elsa_pen
        return metrics

    def generate_recommendations(self, uid, k=50):
        self.model.eval()
        with torch.no_grad():
            all_embs = self.model.calc_cf_embeddings()
            n_entities = self.data_loader.n_entities; n_items = self.data_loader.n_items
            user_emb = all_embs[uid+n_entities].unsqueeze(0)
            item_embs = all_embs[:n_items]
            scores = torch.matmul(user_emb, item_embs.transpose(0,1)).squeeze(0)
            _, top_items = torch.topk(scores, k=k)
            return top_items.cpu().numpy().tolist(), scores[top_items].cpu().numpy().tolist()

    def load_existing_recommendations(self, uid, k=50):
        path = f"datasets/modified_dataset/trained_models/recommendations/candidate_recommendations_user{uid}.txt"
        recs, scores = [], []
        if not os.path.exists(path): return None, None
        with open(path) as f:
            for line in f:
                if (not line.strip()) or line.strip().startswith("#"): continue
                parts = line.strip().split(" | ")
                if len(parts)>=2:
                    recs.append(int(parts[0])); scores.append(float(parts[1]))
        return recs[:k], scores[:k]

    def run_user_examples(self):
        sel_users_file = "datasets/modified_dataset/trained_models/recommendations/selected_user_ids.json"
        if not os.path.exists(sel_users_file):
            print(f"❌ {sel_users_file} not found"); return
        with open(sel_users_file) as f:
            user_data = json.load(f)
        profiles = user_data['user_profiles']

        for i, profile in enumerate(profiles, 1):
            uid = profile['user_id']
            age = profile['age']
            orig_recs, orig_scores = self.load_existing_recommendations(uid, k=50)
            if orig_recs is None or orig_scores is None:
                print(f"❌ No recommendations for user {uid}"); continue
            print(f"\n=== USER {i}/5: ID {uid}, Age {age} ({self.age_group_descriptions.get(profile.get('age_group'))}) ===")
            for metric in self.CNM_METRICS:
                print(f"\n🔄 Metric: {metric.replace('_', ' ').title()} ...")
                candidate_pool = orig_recs[:50]
                pool_scores = orig_scores[:50]
                cnm_scores = self.compute_cnm_scores(uid, candidate_pool)
                reranked, reranked_scores = self.rerank_by_cnm(candidate_pool, pool_scores, cnm_scores, metric)
                for k in [10, 20, 30]:
                    before_list = candidate_pool[:k]
                    after_list = reranked[:k]
                    print(f"\n----- Cutoff k={k} -----")
                    print(f"{'Pos':<4} | {'Original Rec':<36} | {'Safe?'} | {'CNM Rec':<36} | {'Safe?'} | {'CNM Score'}")
                    print("-" * 110)
                    for pos in range(min(k, 10)):
                        orig_id = before_list[pos] if pos < len(before_list) else None
                        orig_safe = "✅" if orig_id and self.is_age_appropriate(age, orig_id) else "❌"
                        orig_title = self.movies_data.get(orig_id, {}).get('title', 'Unknown')[:34] if orig_id else "N/A"
                        filt_id = after_list[pos] if pos < len(after_list) else None
                        filt_safe = "✅" if filt_id and self.is_age_appropriate(age, filt_id) else "❌"
                        filt_title = self.movies_data.get(filt_id, {}).get('title', 'Unknown')[:34] if filt_id else "N/A"
                        cnm_val = cnm_scores[metric][filt_id] if (filt_id is not None and filt_id in cnm_scores[metric]) else 0.0
                        print(f"{pos + 1:<4} | {orig_title:<36} | {orig_safe:<5} | {filt_title:<36} | {filt_safe:<5} | {cnm_val:.4f}")

    def evaluate_all_users(self, under_18_only=False):
        try:
            target_k = int(input("Enter cutoff k (e.g. 10, 20, 30): ").strip())
        except:
            print("❌ Invalid k value")
            return

        results_dir = Path("results_cnm_custom_k")
        results_dir.mkdir(exist_ok=True)

        start_time = datetime.now()
        start_msg = f"[START] CNM evaluation started at {start_time.strftime('%Y-%m-%d %H:%M:%S')}"
        print(start_msg)

        pool_size = target_k + 15

        if under_18_only:
            print("📊 Evaluating UNDER-18 users...")
            test_users = [u for u in self.test_interactions
                          if self.users_data[u]['age_group'] == 1]
            print(f"   🧒 Found {len(test_users)} under-18 users")
        else:
            print("📊 Evaluating ALL users...")
            test_users = list(self.test_interactions.keys())
            print(f"   👥 Found {len(test_users)} users")

        user_original_recs = {}
        user_original_scores = {}
        user_profiles = {}
        user_cnm_scores = {}
        user_baseline_metrics = {}

        print(f"\n⏳ Precomputing CNM scores for pool size = {pool_size}...")
        total = len(test_users)
        for idx, uid in enumerate(test_users, 1):
            if idx % 25 == 0 or idx == total:
                now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                print(f"   Progress: {idx}/{total} ({idx/total*100:.1f}%) | Time: {now}")
            try:
                recs, scores = self.generate_recommendations(uid, k=pool_size)
                user_original_recs[uid] = recs
                user_original_scores[uid] = scores
                user_profiles[uid] = self.users_data[uid]
                user_cnm_scores[uid] = self.compute_cnm_scores(uid, recs)
                base_metrics = self.evaluate_metrics(uid, recs[:target_k], k_values=[target_k])
                if base_metrics:
                    base_metrics['user_id'] = uid
                    base_metrics['user_age'] = self.users_data[uid]['age']
                    user_baseline_metrics[uid] = base_metrics
            except Exception as e:
                print(f"   ⚠️ Skipping user {uid}: {e}")
                continue

        results_by_metric = {}
        for metric in self.CNM_METRICS:
            print(f"\n🔄 Evaluating CNM metric: {metric}")
            baseline_metrics = []
            cnm_metrics = []
            for idx, uid in enumerate(test_users, 1):
                if idx % 25 == 0 or idx == total:
                    print(f"   {metric}: processed {idx}/{total} users")
                try:
                    if uid not in user_cnm_scores or uid not in user_baseline_metrics:
                        continue
                    baseline_metrics.append(user_baseline_metrics[uid])
                    original_recs = user_original_recs[uid]
                    original_scores = user_original_scores[uid]
                    cnm_scores = user_cnm_scores[uid]
                    reranked, _ = self.rerank_by_cnm(
                        original_recs, original_scores, cnm_scores, metric
                    )
                    filt_metrics = self.evaluate_metrics(uid, reranked[:target_k], k_values=[target_k])
                    if filt_metrics:
                        filt_metrics['user_id'] = uid
                        filt_metrics['user_age'] = user_profiles[uid]['age']
                        cnm_metrics.append(filt_metrics)
                except Exception as e:
                    print(f"   ⚠️ Error for user {uid}: {e}")
                    continue
            results_by_metric[metric] = {
                'baseline_metrics': baseline_metrics,
                'cnm_metrics': cnm_metrics
            }
            print(f"   ✅ Done: {metric}")

        out_json = results_dir / f"cnm_under18_{under_18_only}_k{target_k}.json"
        out_txt = results_dir / f"cnm_under18_{under_18_only}_k{target_k}.txt"

        # Also save to CNM_RESULTS_K folder for consistency
        cnm_results_dir = Path(f"CNM_RESULTS_K")
        cnm_results_dir.mkdir(exist_ok=True)
        cnm_json = cnm_results_dir / f"cnm_results_{'under18' if under_18_only else 'all'}_k{target_k}.json"
        cnm_txt = cnm_results_dir / f"cnm_results_{'under18' if under_18_only else 'all'}_k{target_k}.txt"

        with open(out_json, 'w') as f:
            json.dump(results_by_metric, f, indent=2)
        
        with open(cnm_json, 'w') as f:
            json.dump(results_by_metric, f, indent=2)

        with open(out_txt, 'w', encoding='utf-8') as f:
            f.write(start_msg + "\n")
            f.write(f"Pool size for CNM computation: {pool_size}\n")
            f.write(f"Target cutoff k: {target_k}\n")
            f.write(f"Users evaluated: {len(test_users)}\n")
            f.write("="*60 + "\n\n")
            for metric_name, result in results_by_metric.items():
                f.write(f"== {metric_name.upper()} ==\n")
                b_avg = np.mean([m[f'precision@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'precision@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"Precision@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                b_avg = np.mean([m[f'recall@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'recall@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"Recall@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                b_avg = np.mean([m[f'ndcg@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'ndcg@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"NDCG@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                f.write("-"*60 + "\n")
            f.write("\n[DONE] End of results.\n")
        
        with open(cnm_txt, 'w', encoding='utf-8') as f:
            f.write(start_msg + "\n")
            f.write(f"Pool size for CNM computation: {pool_size}\n")
            f.write(f"Target cutoff k: {target_k}\n")
            f.write(f"Users evaluated: {len(test_users)}\n")
            f.write("="*60 + "\n\n")
            for metric_name, result in results_by_metric.items():
                f.write(f"== {metric_name.upper()} ==\n")
                b_avg = np.mean([m[f'precision@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'precision@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"Precision@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                b_avg = np.mean([m[f'recall@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'recall@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"Recall@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                b_avg = np.mean([m[f'ndcg@{target_k}'] for m in result['baseline_metrics']])
                c_avg = np.mean([m[f'ndcg@{target_k}'] for m in result['cnm_metrics']])
                f.write(f"NDCG@{target_k}: {b_avg:.4f} -> {c_avg:.4f} ({c_avg-b_avg:+.4f})\n")
                f.write("-"*60 + "\n")
            f.write("\n[DONE] End of results.\n")

        print(f"\n💾 JSON saved to: {out_json}")
        print(f"💾 TXT summary saved to: {out_txt}")
        print(f"📊 CNM results also saved to: {cnm_json}")
        print(f"📄 CNM summary also saved to: {cnm_txt}")
        
        # Run statistical significance tests for each CNM metric
        print(f"\n🔬 Running statistical significance tests...")
        
        # Create CNM_RESULTS_K directory
        cnm_results_dir = Path(f"CNM_RESULTS_K")
        cnm_results_dir.mkdir(exist_ok=True)
        
        # Save statistical test results to files
        stats_prefix = f"cnm_stats_{'under18' if under_18_only else 'all'}_k{target_k}"
        stats_json_file = cnm_results_dir / f"{stats_prefix}.json"
        stats_txt_file = cnm_results_dir / f"{stats_prefix}.txt"
        
        # Collect all statistical test results
        all_stats_results = {}
        
        # Redirect print to both console and file
        import io
        from contextlib import redirect_stdout
        
        # Capture statistical output
        stats_output = io.StringIO()
        
        with redirect_stdout(stats_output):
            for metric_name, result in results_by_metric.items():
                baseline_metrics = result['baseline_metrics']
                cnm_metrics = result['cnm_metrics']
                if len(baseline_metrics) > 0 and len(cnm_metrics) > 0:
                    # Store stats results for JSON
                    stats_data = self.collect_statistical_data(baseline_metrics, cnm_metrics, metric_name, target_k)
                    all_stats_results[metric_name] = stats_data
                    
                    # Print to console and capture for file
                    self.run_statistical_tests(baseline_metrics, cnm_metrics, metric_name, target_k)
            
            # Print comprehensive statistical summary
            summary_data = self.collect_summary_data(results_by_metric, target_k)
            all_stats_results['comprehensive_summary'] = summary_data
            self.print_statistical_summary(results_by_metric, target_k)
        
        # Print to console (repeat the output that was captured)
        stats_text = stats_output.getvalue()
        print(stats_text)
        
        # Save to JSON file
        with open(stats_json_file, 'w') as f:
            json.dump(all_stats_results, f, indent=2)
        
        # Save to text file
        with open(stats_txt_file, 'w', encoding='utf-8') as f:
            f.write(f"CNM RERANKER STATISTICAL ANALYSIS REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Target k: {target_k}\n")
            f.write(f"User group: {'Under-18 only' if under_18_only else 'All users'}\n")
            f.write(f"Users evaluated: {len(test_users)}\n")
            f.write("="*80 + "\n\n")
            f.write(stats_text)
        
        print(f"\n💾 Statistical results saved:")
        print(f"   📊 JSON: {stats_json_file}")
        print(f"   📄 TXT: {stats_txt_file}")
        
        return results_by_metric

    def print_cnm_batch_results(self, results_by_metric, metric_name):
        result = results_by_metric[metric_name]
        baseline_metrics = result['baseline_metrics']; cnm_metrics = result['cnm_metrics']
        print(f"\n{metric_name} - Users: {len(baseline_metrics)}")
        for m in ['precision@10','recall@10','ndcg@10','elsa_ndcg@10','elsa_violations@10','elsa_penalty@10']:
            bavg = np.mean([u[m] for u in baseline_metrics])
            favg = np.mean([u[m] for u in cnm_metrics])
            print(f"{m}: {bavg:.4f} -> {favg:.4f} ({favg-bavg:+.4f})")

    def run_statistical_tests(self, baseline_metrics, cnm_metrics, metric_name, k_value):
        """
        Run paired t-test and Wilcoxon signed-rank test for baseline vs CNM reranking.
        Prints significance analysis for each evaluation metric.
        """
        eval_metric_names = [
            f'precision@{k_value}', f'recall@{k_value}', f'ndcg@{k_value}',
            f'elsa_ndcg@{k_value}', f'elsa_violations@{k_value}', f'elsa_penalty@{k_value}'
        ]

        print("\n" + "="*80)
        print(f"STATISTICAL SIGNIFICANCE TESTS - CNM RERANKER ({metric_name})")
        print("="*80)

        # Paired t-test table
        print("\n" + "="*80)
        print(f"PAIRED T-TEST RESULTS (@{k_value})")
        print("="*80)
        print(f"{'Metric':<20} | {'Mean (CNM)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'t-stat':<12} | {'p-value':<10} | {'Significant':<12}")
        print("-" * 100)
        
        for eval_metric in eval_metric_names:
            baseline = np.array([m[eval_metric] for m in baseline_metrics])
            cnm = np.array([m[eval_metric] for m in cnm_metrics])
            
            if len(baseline) != len(cnm) or len(baseline) == 0:
                mean_cnm = mean_baseline = mean_diff = t_stat = t_p = None
                sig_t = False
            else:
                mean_cnm = np.mean(cnm)
                mean_baseline = np.mean(baseline)
                mean_diff = mean_cnm - mean_baseline
                try:
                    t_stat, t_p = ttest_rel(cnm, baseline, nan_policy='omit')
                except Exception:
                    t_stat, t_p = None, None
                sig_t = t_p is not None and t_p < 0.05
            
            # Format p-value to 3 decimals
            pval_str = f"{t_p:.3f}" if t_p is not None else "NA"
            mean_cnm_str = f"{mean_cnm:.4f}" if mean_cnm is not None else "NA"
            mean_baseline_str = f"{mean_baseline:.4f}" if mean_baseline is not None else "NA"
            mean_diff_str = f"{mean_diff:+.4f}" if mean_diff is not None else "NA"
            t_stat_str = f"{t_stat:.4f}" if t_stat is not None else "NA"
            
            print(f"{eval_metric:<20} | {mean_cnm_str:<15} | {mean_baseline_str:<15} | {mean_diff_str:<10} | {t_stat_str:<12} | {pval_str:<10} | {'Yes' if sig_t else 'No':<12}")
        print("-" * 100)

        # Wilcoxon table
        print("\n" + "="*80)
        print(f"WILCOXON SIGNED-RANK TEST RESULTS (@{k_value})")
        print("="*80)
        print(f"{'Metric':<20} | {'Mean (CNM)':<15} | {'Mean (Baseline)':<15} | {'Diff':<10} | {'W-stat':<12} | {'p-value':<10} | {'Significant':<12}")
        print("-" * 100)
        
        for eval_metric in eval_metric_names:
            baseline = np.array([m[eval_metric] for m in baseline_metrics])
            cnm = np.array([m[eval_metric] for m in cnm_metrics])
            
            if len(baseline) != len(cnm) or len(baseline) == 0:
                mean_cnm = mean_baseline = mean_diff = w_stat = w_p = None
                sig_w = False
            else:
                mean_cnm = np.mean(cnm)
                mean_baseline = np.mean(baseline)
                mean_diff = mean_cnm - mean_baseline
                try:
                    w_stat, w_p = wilcoxon(cnm, baseline)
                except Exception:
                    w_stat, w_p = None, None
                sig_w = w_p is not None and w_p < 0.05
            
            # Format p-value to 3 decimals
            pval_str = f"{w_p:.3f}" if w_p is not None else "NA"
            mean_cnm_str = f"{mean_cnm:.4f}" if mean_cnm is not None else "NA"
            mean_baseline_str = f"{mean_baseline:.4f}" if mean_baseline is not None else "NA"
            mean_diff_str = f"{mean_diff:+.4f}" if mean_diff is not None else "NA"
            w_stat_str = str(w_stat) if w_stat is not None else "NA"
            
            print(f"{eval_metric:<20} | {mean_cnm_str:<15} | {mean_baseline_str:<15} | {mean_diff_str:<10} | {w_stat_str:<12} | {pval_str:<10} | {'Yes' if sig_w else 'No':<12}")
        print("-" * 100)

    def print_statistical_summary(self, results_by_metric, target_k):
        """
        Print a comprehensive statistical summary across all CNM metrics.
        Shows which CNM metrics provide statistically significant improvements.
        """
        print("\n" + "="*120)
        print("COMPREHENSIVE STATISTICAL SIGNIFICANCE SUMMARY")
        print("="*120)
        print(f"{'CNM Metric':<25} | {'Precision':<12} | {'Recall':<12} | {'NDCG':<12} | {'ELSA-NDCG':<12} | {'ELSA-Viol':<12} | {'ELSA-Pen':<12}")
        print(f"{'(vs Baseline)':<25} | {'@{} p-val':<12} | {'@{} p-val':<12} | {'@{} p-val':<12} | {'@{} p-val':<12} | {'@{} p-val':<12} | {'@{} p-val':<12}".format(target_k, target_k, target_k, target_k, target_k, target_k))
        print("-" * 120)
        
        eval_metrics = [f'precision@{target_k}', f'recall@{target_k}', f'ndcg@{target_k}', 
                       f'elsa_ndcg@{target_k}', f'elsa_violations@{target_k}', f'elsa_penalty@{target_k}']
        
        for cnm_metric, result in results_by_metric.items():
            baseline_metrics = result['baseline_metrics']
            cnm_metrics = result['cnm_metrics']
            
            if len(baseline_metrics) == 0 or len(cnm_metrics) == 0:
                print(f"{cnm_metric:<25} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12} | {'N/A':<12}")
                continue
            
            p_values = []
            improvements = []
            
            for eval_metric in eval_metrics:
                baseline = np.array([m[eval_metric] for m in baseline_metrics])
                cnm = np.array([m[eval_metric] for m in cnm_metrics])
                
                try:
                    _, p_val = ttest_rel(cnm, baseline, nan_policy='omit')
                    improvement = np.mean(cnm) - np.mean(baseline)
                    
                    # Format: p-value with significance indicator
                    if p_val < 0.001:
                        p_str = f"{p_val:.3f}***"
                    elif p_val < 0.01:
                        p_str = f"{p_val:.3f}**"
                    elif p_val < 0.05:
                        p_str = f"{p_val:.3f}*"
                    else:
                        p_str = f"{p_val:.3f}"
                    
                    # Add improvement direction
                    if improvement > 0:
                        p_str = f"[+]{p_str}"
                    elif improvement < 0:
                        p_str = f"[-]{p_str}"
                    else:
                        p_str = f"[=]{p_str}"
                        
                    p_values.append(p_str[:11])  # Truncate to fit column
                    
                except Exception:
                    p_values.append("ERROR")
            
            print(f"{cnm_metric:<25} | {p_values[0]:<12} | {p_values[1]:<12} | {p_values[2]:<12} | {p_values[3]:<12} | {p_values[4]:<12} | {p_values[5]:<12}")
        
        print("-" * 120)
        print("Legend: [+]=Improvement, [-]=Degradation, [=]=No Change, *p<0.05, **p<0.01, ***p<0.001")
        print("="*120)

    def collect_statistical_data(self, baseline_metrics, cnm_metrics, metric_name, k_value):
        """
        Collect statistical test results in structured format for JSON export.
        """
        eval_metric_names = [
            f'precision@{k_value}', f'recall@{k_value}', f'ndcg@{k_value}',
            f'elsa_ndcg@{k_value}', f'elsa_violations@{k_value}', f'elsa_penalty@{k_value}'
        ]
        
        stats_data = {
            'cnm_metric': metric_name,
            'k_value': k_value,
            'sample_size': len(baseline_metrics),
            'paired_t_test': {},
            'wilcoxon_test': {}
        }
        
        for eval_metric in eval_metric_names:
            baseline = np.array([m[eval_metric] for m in baseline_metrics])
            cnm = np.array([m[eval_metric] for m in cnm_metrics])
            
            if len(baseline) == len(cnm) and len(baseline) > 0:
                mean_cnm = np.mean(cnm)
                mean_baseline = np.mean(baseline)
                mean_diff = mean_cnm - mean_baseline
                
                # Paired t-test
                try:
                    t_stat, t_p = ttest_rel(cnm, baseline, nan_policy='omit')
                    stats_data['paired_t_test'][eval_metric] = {
                        'mean_cnm': float(mean_cnm),
                        'mean_baseline': float(mean_baseline),
                        'mean_difference': float(mean_diff),
                        't_statistic': float(t_stat),
                        'p_value': float(t_p),
                        'significant': bool(t_p < 0.05),
                        'effect_direction': 'improvement' if mean_diff > 0 else 'degradation' if mean_diff < 0 else 'no_change'
                    }
                except Exception as e:
                    stats_data['paired_t_test'][eval_metric] = {'error': str(e)}
                
                # Wilcoxon test
                try:
                    w_stat, w_p = wilcoxon(cnm, baseline)
                    stats_data['wilcoxon_test'][eval_metric] = {
                        'mean_cnm': float(mean_cnm),
                        'mean_baseline': float(mean_baseline),
                        'mean_difference': float(mean_diff),
                        'w_statistic': float(w_stat),
                        'p_value': float(w_p),
                        'significant': bool(w_p < 0.05),
                        'effect_direction': 'improvement' if mean_diff > 0 else 'degradation' if mean_diff < 0 else 'no_change'
                    }
                except Exception as e:
                    stats_data['wilcoxon_test'][eval_metric] = {'error': str(e)}
            else:
                stats_data['paired_t_test'][eval_metric] = {'error': 'insufficient_data'}
                stats_data['wilcoxon_test'][eval_metric] = {'error': 'insufficient_data'}
        
        return stats_data

    def collect_summary_data(self, results_by_metric, target_k):
        """
        Collect comprehensive summary data for JSON export.
        """
        eval_metrics = [f'precision@{target_k}', f'recall@{target_k}', f'ndcg@{target_k}', 
                       f'elsa_ndcg@{target_k}', f'elsa_violations@{target_k}', f'elsa_penalty@{target_k}']
        
        summary_data = {
            'target_k': target_k,
            'cnm_metrics_comparison': {}
        }
        
        for cnm_metric, result in results_by_metric.items():
            baseline_metrics = result['baseline_metrics']
            cnm_metrics = result['cnm_metrics']
            
            if len(baseline_metrics) == 0 or len(cnm_metrics) == 0:
                summary_data['cnm_metrics_comparison'][cnm_metric] = {'error': 'no_data'}
                continue
            
            metric_summary = {
                'sample_size': len(baseline_metrics),
                'evaluation_metrics': {}
            }
            
            for eval_metric in eval_metrics:
                baseline = np.array([m[eval_metric] for m in baseline_metrics])
                cnm = np.array([m[eval_metric] for m in cnm_metrics])
                
                try:
                    _, p_val = ttest_rel(cnm, baseline, nan_policy='omit')
                    improvement = np.mean(cnm) - np.mean(baseline)
                    
                    significance_level = 'none'
                    if p_val < 0.001:
                        significance_level = 'highly_significant'
                    elif p_val < 0.01:
                        significance_level = 'very_significant'
                    elif p_val < 0.05:
                        significance_level = 'significant'
                    
                    metric_summary['evaluation_metrics'][eval_metric] = {
                        'mean_baseline': float(np.mean(baseline)),
                        'mean_cnm': float(np.mean(cnm)),
                        'improvement': float(improvement),
                        'p_value': float(p_val),
                        'significance_level': significance_level,
                        'effect_direction': 'improvement' if improvement > 0 else 'degradation' if improvement < 0 else 'no_change'
                    }
                except Exception as e:
                    metric_summary['evaluation_metrics'][eval_metric] = {'error': str(e)}
            
            summary_data['cnm_metrics_comparison'][cnm_metric] = metric_summary
        
        return summary_data

    def save_cnm_batch_results(self, results_by_metric, output_prefix):
        # Save to both original and new CNM_RESULTS_K folder
        folder = Path("results_cnm_customk"); folder.mkdir(exist_ok=True)
        cnm_folder = Path("CNM_RESULTS_K"); cnm_folder.mkdir(exist_ok=True)
        
        with open(folder/f"{output_prefix}.json","w") as f: 
            json.dump(results_by_metric,f,indent=2)
        with open(cnm_folder/f"{output_prefix}.json","w") as f: 
            json.dump(results_by_metric,f,indent=2)
        
        print(f"💾 Results saved to: {folder/f'{output_prefix}.json'}")
        print(f"📊 Results also saved to: {cnm_folder/f'{output_prefix}.json'}")


def main():
    print("CNM RERANKER (ELSA Removed)")
    print("1. 5-user examples")
    print("2. Batch - All users")
    print("3. Batch - Under-18 users")
    print("4. Batch - Both")
    choice = input("Select: ").strip()
    r = CNMReranker()
    
    # Load both data and model for all options
    r.load_data(); r.load_model()
    if choice=="1":
        r.run_user_examples()
    elif choice=="2":
        res=r.evaluate_all_users(False)
        print(f"\n📊 Summary for all CNM metrics:")
        for m in r.CNM_METRICS: 
            r.print_cnm_batch_results(res,m)
        r.save_cnm_batch_results(res,"cnm_all_users")
    elif choice=="3":
        res=r.evaluate_all_users(True)
        print(f"\n📊 Summary for all CNM metrics:")
        for m in r.CNM_METRICS: 
            r.print_cnm_batch_results(res,m)
        r.save_cnm_batch_results(res,"cnm_under18")
    elif choice=="4":
        print("\n🔄 Running ALL users evaluation...")
        res_all=r.evaluate_all_users(False)
        r.save_cnm_batch_results(res_all,"cnm_all_users")
        print("\n🔄 Running UNDER-18 users evaluation...")
        res_u18=r.evaluate_all_users(True)
        r.save_cnm_batch_results(res_u18,"cnm_under18")


if __name__=="__main__":
    main()
