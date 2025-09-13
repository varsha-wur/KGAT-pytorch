#!/usr/bin/env python
"""
Quick training script that saves model weights after minimal training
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

def quick_train_and_save(model, data, device, save_path, epochs=1):
    """Quick training for a few iterations and save the model"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    print(f"Quick training for {epochs} epoch(s)...")
    
    for epoch in range(epochs):
        # CF Training
        cf_batch_size = 1024
        n_cf_batch = data.n_cf_train // cf_batch_size + 1
        
        for iter in range(min(100, n_cf_batch)):  # Limit to 100 iterations for speed
            time0 = time()
            batch_user, batch_pos_item, batch_neg_item = data.generate_cf_batch(data.train_user_dict, cf_batch_size)
            batch_user = batch_user.to(device)
            batch_pos_item = batch_pos_item.to(device) 
            batch_neg_item = batch_neg_item.to(device)

            batch_loss, _, _ = model(batch_user, batch_pos_item, batch_neg_item, mode='train_cf')

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            
            if iter % 20 == 0:
                print(f"Epoch {epoch+1} Iter {iter+1:03d} | Loss: {batch_loss.item():.4f} | Time: {time()-time0:.1f}s")
        
        # KG Training (just a few iterations)
        kg_batch_size = 2048
        n_kg_batch = data.n_kg_train // kg_batch_size + 1
        
        for iter in range(min(50, n_kg_batch)):  # Limit to 50 iterations for speed
            time0 = time()
            batch_head, batch_relation, batch_pos_tail, batch_neg_tail = data.generate_kg_batch(data.train_kg_dict, kg_batch_size, data.n_users_entities)
            batch_head = batch_head.to(device)
            batch_relation = batch_relation.to(device)
            batch_pos_tail = batch_pos_tail.to(device)
            batch_neg_tail = batch_neg_tail.to(device)

            batch_loss, _, _ = model(batch_head, batch_relation, batch_pos_tail, batch_neg_tail, mode='train_kg')

            optimizer.zero_grad()
            batch_loss.backward()
            optimizer.step()
            
            if iter % 20 == 0:
                print(f"KG Epoch {epoch+1} Iter {iter+1:03d} | Loss: {batch_loss.item():.4f} | Time: {time()-time0:.1f}s")
    
    # Save the model
    print(f"Saving model to {save_path}")
    torch.save({
        'model_state_dict': model.state_dict(),
        'args': model.args if hasattr(model, 'args') else None
    }, save_path)
    print("Model saved successfully!")

def main():
    args = parser_kgat.parse_kgat_args()
    
    # Add argument for mode
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['eval_only', 'quick_train'], default='eval_only',
                       help='eval_only: just evaluate with pretrained embeddings, quick_train: do minimal training then evaluate')
    mode_args, _ = parser.parse_known_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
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
        
        # Load user embeddings
        model.entity_user_embed.weight.data[:data.n_users] = torch.tensor(pretrain_data['user_embed'])
        # Load item embeddings 
        model.entity_user_embed.weight.data[data.n_users:data.n_users + data.n_items] = torch.tensor(pretrain_data['item_embed'])
        print("Pretrained embeddings loaded successfully!")
    
    model = model.to(device)
    
    # Create save directory
    save_dir = "trained_model/KGAT/amazon-book/quick_model"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "kgat_model.pth")
    
    if mode_args.mode == 'quick_train':
        # Do quick training and save
        quick_train_and_save(model, data, device, save_path, epochs=1)
        print(f"Model weights saved to: {save_path}")
    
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
    
    if mode_args.mode == 'quick_train':
        print(f"\n💾 Model weights are saved at: {save_path}")
        print("You can load these weights later for further training or evaluation.")

if __name__ == '__main__':
    main()
