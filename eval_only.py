#!/usr/bin/env python
"""
Quick evaluation script for KGAT model without training
"""

import os
import sys
import torch
import numpy as np
import random
import logging
from time import time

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

# Load metrics
spec = importlib.util.spec_from_file_location("metrics", "utils/metrics.py")
metrics_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics_module)

def evaluate(model, data, Ks, device):
    test_batch_size = 100
    train_user_dict = data.train_user_dict
    test_user_dict = data.test_user_dict

    model.eval()

    user_ids = list(test_user_dict.keys())
    user_ids_batches = [user_ids[i: i + test_batch_size] for i in range(0, len(user_ids), test_batch_size)]
    user_ids_batches = [torch.LongTensor(d) for d in user_ids_batches]

    n_items = data.n_items
    item_ids = torch.arange(n_items, dtype=torch.long).to(device)

    cf_scores = []
    metric_names = ['precision', 'recall', 'ndcg']
    metrics_dict = {}
    for k in Ks:
        metrics_dict[k] = {}
        for m in metric_names:
            metrics_dict[k][m] = []

    with torch.no_grad():
        for batch_user_ids in user_ids_batches:
            batch_user_ids = batch_user_ids.to(device)

            batch_scores = model(batch_user_ids, item_ids, mode='predict')
            batch_scores = batch_scores.cpu()
            batch_metrics = metrics_module.calc_metrics_at_k(batch_scores, train_user_dict, test_user_dict, batch_user_ids.cpu().numpy(), item_ids.cpu().numpy(), Ks)

            cf_scores.append(batch_scores)
            for k in Ks:
                for m in metric_names:
                    metrics_dict[k][m].append(torch.tensor(batch_metrics[k][m]))

    cf_scores = torch.cat(cf_scores, dim=0)
    for k in Ks:
        for m in metric_names:
            metrics_dict[k][m] = torch.cat(metrics_dict[k][m]).mean().item()

    return metrics_dict

def main():
    args = parser_kgat.parse_kgat_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Loading data...")
    
    # Set up simple logging
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logger = logging.getLogger()
    
    data = loader_kgat.DataLoaderKGAT(args, logging=logger)
    
    print("Initializing model...")
    model = KGAT_module.KGAT(args, data.n_users, data.n_entities, data.n_relations)
    
    if args.use_pretrain == 1:
        print("Loading pretrained embeddings...")
        pretrain_path = os.path.join(args.pretrain_embedding_dir, 'amazon-book', 'mf.npz')
        pretrain_data = np.load(pretrain_path)
        print(f"User embed shape: {pretrain_data['user_embed'].shape}")
        print(f"Item embed shape: {pretrain_data['item_embed'].shape}")
        print(f"Model user embeddings: {data.n_users}")
        print(f"Model total entities: {data.n_users + data.n_entities}")
        
        # Load user embeddings
        model.entity_user_embed.weight.data[:data.n_users] = torch.tensor(pretrain_data['user_embed'])
        # Load item embeddings 
        model.entity_user_embed.weight.data[data.n_users:data.n_users + data.n_items] = torch.tensor(pretrain_data['item_embed'])
        print("Pretrained embeddings loaded successfully!")
    
    model = model.to(device)
    
    print("Running evaluation...")
    Ks = [20]  # Evaluate at K=20
    metrics_dict = evaluate(model, data, Ks, device)
    
    print("\n" + "="*50)
    print("📊 KGAT MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Dataset: Amazon-book")
    print(f"Users: {data.n_users:,}")
    print(f"Items: {data.n_items:,}")
    print(f"Entities: {data.n_entities:,}")
    print(f"Training interactions: {data.n_cf_train:,}")
    print(f"Test interactions: {data.n_cf_test:,}")
    print("-"*50)
    
    for k in Ks:
        print(f"Metrics @{k}:")
        print(f"  Precision@{k}: {metrics_dict[k]['precision']:.4f}")
        print(f"  Recall@{k}:    {metrics_dict[k]['recall']:.4f}")
        print(f"  NDCG@{k}:      {metrics_dict[k]['ndcg']:.4f}")
    print("="*50)

if __name__ == '__main__':
    main()
