import os
import sys
import random
from time import time
import importlib.util

import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim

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
log_helper = load_module_from_path("log_helper", os.path.join(current_dir, 'utils', 'log_helper.py'))
metrics = load_module_from_path("metrics", os.path.join(current_dir, 'utils', 'metrics.py'))
model_helper = load_module_from_path("model_helper", os.path.join(current_dir, 'utils', 'model_helper.py'))

from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT

# Use functions from loaded modules
parse_kgat_args = parser_kgat.parse_kgat_args
create_log_id = log_helper.create_log_id
logging_config = log_helper.logging_config
calc_metrics_at_k = metrics.calc_metrics_at_k
early_stopping = model_helper.early_stopping
save_model = model_helper.save_model
load_model = model_helper.load_model

def evaluate(model, dataloader, Ks, device, eval_type='test'):
    """
    Evaluate model on validation or test set
    eval_type: 'validation' or 'test'
    """
    test_batch_size = dataloader.test_batch_size
    train_user_dict = dataloader.train_user_dict
    
    # Choose which dataset to evaluate on
    if eval_type == 'validation':
        eval_user_dict = dataloader.valid_user_dict
    else:
        eval_user_dict = dataloader.test_user_dict

    model.eval()

    user_ids = list(eval_user_dict.keys())
    user_ids_batches = [user_ids[i: i + test_batch_size] for i in range(0, len(user_ids), test_batch_size)]
    
    import torch
    user_ids_batches = [torch.LongTensor(d) for d in user_ids_batches]

    n_items = dataloader.n_items
    item_ids = torch.arange(n_items, dtype=torch.long).to(device)

    cf_scores = []
    metric_names = ['precision', 'recall', 'ndcg']
    metrics_dict = {k: {m: [] for m in metric_names} for k in Ks}

    with torch.no_grad():
        for batch_user_ids in user_ids_batches:
            batch_user_ids = batch_user_ids.to(device)

            batch_scores = model(batch_user_ids, item_ids, mode='predict')       # (n_batch_users, n_items)

            batch_scores = batch_scores.cpu()
            batch_metrics = calc_metrics_at_k(batch_scores, train_user_dict, eval_user_dict, batch_user_ids.cpu().numpy(), item_ids.cpu().numpy(), Ks)

            cf_scores.append(batch_scores)
            for k in Ks:
                for m in metric_names:
                    metrics_dict[k][m].append(torch.tensor(batch_metrics[k][m]))

    cf_scores = torch.cat(cf_scores, dim=0)
    for k in Ks:
        for m in metric_names:
            metrics_dict[k][m] = torch.cat(metrics_dict[k][m]).mean().item()

    return metrics_dict


def train(args):
    # seed
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    import torch
    torch.manual_seed(args.seed)

    log_save_id = create_log_id(args.save_dir)
    logging_config(folder=args.save_dir, name='log{:d}'.format(log_save_id), no_console=False)
    logging = log_helper.logging

    # GPU / CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Initialize metric history file
    import os
    import json
    metric_history_file = os.path.join(args.save_dir, f'metric_history_{log_save_id}.json')
    metric_history = {
        'experiment_info': {
            'dataset': args.data_name,
            'model': 'KGAT',
            'embed_dim': args.embed_dim,
            'relation_dim': args.relation_dim,
            'aggregation_type': args.aggregation_type,
            'conv_dim_list': args.conv_dim_list,
            'mess_dropout': args.mess_dropout,
            'lr': args.lr,
            'cf_batch_size': args.cf_batch_size,
            'kg_batch_size': args.kg_batch_size,
            'cf_l2loss_lambda': args.cf_l2loss_lambda,
            'kg_l2loss_lambda': args.kg_l2loss_lambda,
            'seed': args.seed,
            'max_epochs': args.n_epoch,
            'device': str(device)
        },
        'training_history': []
    }

    # load data
    data = DataLoaderKGAT(args, logging)
    if args.use_pretrain == 1:
        user_pre_embed = torch.tensor(data.user_pre_embed)
        item_pre_embed = torch.tensor(data.item_pre_embed)
    else:
        user_pre_embed, item_pre_embed = None, None

    # construct model & optimizer
    model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in, user_pre_embed, item_pre_embed)
    if args.use_pretrain == 2:
        model = load_model(model, args.pretrain_model_path)

    model.to(device)
    logging.info(model)

    cf_optimizer = optim.Adam(model.parameters(), lr=args.lr)
    kg_optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # initialize metrics
    best_epoch = -1
    best_recall = 0

    Ks = eval(args.Ks)
    k_min = min(Ks)
    k_max = max(Ks)

    epoch_list = []
    metrics_list = {k: {'precision': [], 'recall': [], 'ndcg': []} for k in Ks}

    # train model
    for epoch in range(1, args.n_epoch + 1):
        time0 = time()
        model.train()

        # train cf
        time1 = time()
        cf_total_loss = 0
        n_cf_batch = data.n_cf_train // data.cf_batch_size + 1

        for iter in range(1, n_cf_batch + 1):
            time2 = time()
            cf_batch_user, cf_batch_pos_item, cf_batch_neg_item = data.generate_cf_batch(data.train_user_dict, data.cf_batch_size)
            cf_batch_user = cf_batch_user.to(device)
            cf_batch_pos_item = cf_batch_pos_item.to(device)
            cf_batch_neg_item = cf_batch_neg_item.to(device)

            cf_batch_loss = model(cf_batch_user, cf_batch_pos_item, cf_batch_neg_item, mode='train_cf')

            cf_batch_loss.backward()
            cf_optimizer.step()
            cf_optimizer.zero_grad()
            cf_total_loss += cf_batch_loss.item()

            if (iter % args.cf_print_every) == 0:
                logging.info('CF Training: Epoch {:04d} Iter {:04d} / {:04d} | Time {:.1f}s | Iter Loss {:.4f} | Iter Mean Loss {:.4f}'.format(epoch, iter, n_cf_batch, time() - time2, cf_batch_loss.item(), cf_total_loss / iter))
        logging.info('CF Training: Epoch {:04d} Total Iter {:04d} | Total Time {:.1f}s | Iter Mean Loss {:.4f}'.format(epoch, n_cf_batch, time() - time1, cf_total_loss / n_cf_batch))

        # train kg
        time1 = time()
        kg_total_loss = 0
        n_kg_batch = data.n_kg_train // data.kg_batch_size + 1

        for iter in range(1, n_kg_batch + 1):
            time2 = time()
            kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail = data.generate_kg_batch(data.train_kg_dict, data.kg_batch_size, data.n_users_entities)
            kg_batch_head = kg_batch_head.to(device)
            kg_batch_relation = kg_batch_relation.to(device)
            kg_batch_pos_tail = kg_batch_pos_tail.to(device)
            kg_batch_neg_tail = kg_batch_neg_tail.to(device)

            kg_batch_loss = model(kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail, mode='train_kg')

            kg_batch_loss.backward()
            kg_optimizer.step()
            kg_optimizer.zero_grad()
            kg_total_loss += kg_batch_loss.item()

            if (iter % args.kg_print_every) == 0:
                logging.info('KG Training: Epoch {:04d} Iter {:04d} / {:04d} | Time {:.1f}s | Iter Loss {:.4f} | Iter Mean Loss {:.4f}'.format(epoch, iter, n_kg_batch, time() - time2, kg_batch_loss.item(), kg_total_loss / iter))
        logging.info('KG Training: Epoch {:04d} Total Iter {:04d} | Total Time {:.1f}s | Iter Mean Loss {:.4f}'.format(epoch, n_kg_batch, time() - time1, kg_total_loss / n_kg_batch))

        logging.info('Training: Epoch {:04d} | Total Time {:.1f}s'.format(epoch, time() - time0))

        # Store training losses for this epoch
        cf_avg_loss = cf_total_loss / n_cf_batch
        kg_avg_loss = kg_total_loss / n_kg_batch

        # evaluate cf on validation set
        if (epoch % args.evaluate_every) == 0 or epoch == args.n_epoch:
            time1 = time()
            
            # Use validation set for intermediate evaluation
            metrics_dict = evaluate(model, data, Ks, device, eval_type='validation')
            eval_time = time() - time1
            
            logging.info('Validation Evaluation: Epoch {:04d} | Total Time {:.1f}s | Precision [{:.4f}, {:.4f}], Recall [{:.4f}, {:.4f}], NDCG [{:.4f}, {:.4f}]'.format(
                epoch, eval_time, metrics_dict[k_min]['precision'], metrics_dict[k_max]['precision'], metrics_dict[k_min]['recall'], metrics_dict[k_max]['recall'], metrics_dict[k_min]['ndcg'], metrics_dict[k_max]['ndcg']))

            # Save detailed metrics to history
            epoch_metrics = {
                'epoch': epoch,
                'training_time': time() - time0,
                'evaluation_time': eval_time,
                'cf_loss': cf_avg_loss,
                'kg_loss': kg_avg_loss,
                'validation_metrics': {}
            }
            
            # Store all K values and metrics for validation
            for k in Ks:
                epoch_metrics['validation_metrics'][f'precision@{k}'] = metrics_dict[k]['precision']
                epoch_metrics['validation_metrics'][f'recall@{k}'] = metrics_dict[k]['recall']
                epoch_metrics['validation_metrics'][f'ndcg@{k}'] = metrics_dict[k]['ndcg']
            
            metric_history['training_history'].append(epoch_metrics)
            
            # Write updated history to file
            with open(metric_history_file, 'w') as f:
                json.dump(metric_history, f, indent=2)

            epoch_list.append(epoch)
            for k in Ks:
                for m in ['precision', 'recall', 'ndcg']:
                    metrics_list[k][m].append(metrics_dict[k][m])

            best_recall, should_stop = early_stopping(metrics_list[k_min]['recall'], args.stopping_steps)

            if metrics_list[k_min]['recall'][-1] == best_recall:
                # Save best model
                save_model(model, args.save_dir, epoch, best_epoch)
                logging.info('Save best model on epoch {:04d}!'.format(epoch))
                best_epoch = epoch
                
                # Mark best epoch in history
                metric_history['training_history'][-1]['is_best'] = True
                with open(metric_history_file, 'w') as f:
                    json.dump(metric_history, f, indent=2)
            
            # Save intermediate model every 10 epochs
            if epoch % 10 == 0 or epoch == args.n_epoch:
                import os
                intermediate_model_path = os.path.join(args.save_dir, f'model_epoch_{epoch:04d}.ckpt')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'cf_optimizer_state_dict': cf_optimizer.state_dict(),
                    'kg_optimizer_state_dict': kg_optimizer.state_dict(),
                    'validation_metrics': metrics_dict,
                    'best_recall': best_recall
                }, intermediate_model_path)
                logging.info(f'Saved intermediate model: {intermediate_model_path}')

            if should_stop:
                break
        else:
            # Even if we don't evaluate, save training losses
            epoch_metrics = {
                'epoch': epoch,
                'training_time': time() - time0,
                'cf_loss': cf_avg_loss,
                'kg_loss': kg_avg_loss,
                'evaluation_skipped': True
            }
            metric_history['training_history'].append(epoch_metrics)
            
            # Write updated history to file every few epochs
            if epoch % 5 == 0:  # Save every 5 epochs to avoid too frequent I/O
                with open(metric_history_file, 'w') as f:
                    json.dump(metric_history, f, indent=2)

    # print best performance on validation
    logging.info('Early stopping at epoch {:04d}, recalled best performance at epoch {:04d}!'.format(epoch, best_epoch))
    best_metrics = [[epoch_list[i], metrics_list[k]['precision'][i], metrics_list[k]['recall'][i], metrics_list[k]['ndcg'][i]] for i, epoch in enumerate(epoch_list) if epoch == best_epoch]
    logging.info('Best Validation Evaluation: Epoch {:04d} | Precision [{:.4f}, {:.4f}], Recall [{:.4f}, {:.4f}], NDCG [{:.4f}, {:.4f}]'.format(
        best_epoch, best_metrics[0][1], best_metrics[-1][1], best_metrics[0][2], best_metrics[-1][2], best_metrics[0][3], best_metrics[-1][3]))

    # Load best model for final test evaluation
    logging.info('Loading best model for final test evaluation...')
    best_model_path = os.path.join(args.save_dir, f'model_{best_epoch:04d}.ckpt')
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        logging.info(f'Loaded best model from epoch {best_epoch}')
    
    # Final evaluation on test set
    logging.info('Performing final evaluation on test set...')
    time1 = time()
    test_metrics_dict = evaluate(model, data, Ks, device, eval_type='test')
    test_eval_time = time() - time1
    
    logging.info('Final Test Evaluation: Total Time {:.1f}s | Precision [{:.4f}, {:.4f}], Recall [{:.4f}, {:.4f}], NDCG [{:.4f}, {:.4f}]'.format(
        test_eval_time, test_metrics_dict[k_min]['precision'], test_metrics_dict[k_max]['precision'], 
        test_metrics_dict[k_min]['recall'], test_metrics_dict[k_max]['recall'], 
        test_metrics_dict[k_min]['ndcg'], test_metrics_dict[k_max]['ndcg']))

    # Add final summary to metric history
    final_results = {
        'best_epoch': best_epoch,
        'total_epochs_trained': epoch,
        'validation_results': {},
        'test_results': {}
    }
    
    # Store best validation results 
    if best_metrics:
        best_epoch_idx = epoch_list.index(best_epoch)
        for k in Ks:
            final_results['validation_results'][f'precision@{k}'] = metrics_list[k]['precision'][best_epoch_idx]
            final_results['validation_results'][f'recall@{k}'] = metrics_list[k]['recall'][best_epoch_idx]
            final_results['validation_results'][f'ndcg@{k}'] = metrics_list[k]['ndcg'][best_epoch_idx]
    
    # Store test results
    for k in Ks:
        final_results['test_results'][f'precision@{k}'] = test_metrics_dict[k]['precision']
        final_results['test_results'][f'recall@{k}'] = test_metrics_dict[k]['recall'] 
        final_results['test_results'][f'ndcg@{k}'] = test_metrics_dict[k]['ndcg']
    
    metric_history['final_results'] = final_results
    
    # Final save of metric history
    with open(metric_history_file, 'w') as f:
        json.dump(metric_history, f, indent=2)
    
    logging.info(f'Metric history saved to: {metric_history_file}')


def predict(args):
    # GPU / CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load data
    data = DataLoaderKGAT(args, None)

    # load model
    model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in)
    model = load_model(model, args.pretrain_model_path)
    model.to(device)

    # predict
    Ks = eval(args.Ks)
    k_min = min(Ks)
    k_max = max(Ks)

    metrics_dict = evaluate(model, data, Ks, device)
    print('CF Evaluation: Precision [{:.4f}, {:.4f}], Recall [{:.4f}, {:.4f}], NDCG [{:.4f}, {:.4f}]'.format(
        metrics_dict[k_min]['precision'][0], metrics_dict[k_max]['precision'][0], metrics_dict[k_min]['recall'][0], metrics_dict[k_max]['recall'][0], metrics_dict[k_min]['ndcg'][0], metrics_dict[k_max]['ndcg'][0]))


if __name__ == '__main__':
    args = parse_kgat_args()
    
    # Override default arguments for MovieLens
    args.data_name = 'modified_dataset'  # Use our MovieLens dataset
    args.data_dir = 'datasets/'          # Base datasets directory
    args.save_dir = 'datasets/modified_dataset/trained_models/'  # Save models in dataset folder
    
    # Training parameters optimized for MovieLens
    args.n_epoch = 500                   # Extended epochs for full training
    args.lr = 0.0001                     # Learning rate
    args.cf_batch_size = 1024            # Collaborative filtering batch size
    args.kg_batch_size = 2048            # Knowledge graph batch size
    args.test_batch_size = 1000          # Test batch size
    
    # Model parameters
    args.embed_dim = 64                  # Embedding dimensions
    args.relation_dim = 64               # Relation embedding dimensions
    args.aggregation_type = 'bi-interaction'  # Aggregation type
    args.conv_dim_list = '[64, 32, 16]'  # Convolution layer dimensions
    args.mess_dropout = '[0.1, 0.1, 0.1]'  # Message dropout
    
    # Regularization
    args.cf_l2loss_lambda = 1e-5         # CF L2 loss weight
    args.kg_l2loss_lambda = 1e-5         # KG L2 loss weight
    
    # Pretrain settings
    args.use_pretrain = 0                # No pretrain for now
    
    # Evaluation settings
    args.Ks = '[10, 20, 50]'             # Top-K values for evaluation
    args.test_flag = 'part'              # Test evaluation mode
    args.stopping_steps = 10             # Early stopping patience (correct parameter name)
    args.evaluate_every = 5              # Evaluate every 5 epochs
    
    print(f"🎬 Starting KGAT training on MovieLens dataset")
    print(f"   Dataset: {args.data_name}")
    print(f"   Epochs: {args.n_epoch}")
    print(f"   Learning rate: {args.lr}")
    print(f"   Embed dim: {args.embed_dim}")
    print(f"   Save dir: {args.save_dir}")
    
    # Create save directory if it doesn't exist
    import os
    os.makedirs(args.save_dir, exist_ok=True)
    
    train(args)
