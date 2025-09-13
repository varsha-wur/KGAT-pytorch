#!/usr/bin/env python3
"""
Plot KGAT training metrics from JSON history file
Creates loss plots and metric plots, showing only every 10 epochs for clarity
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

def load_training_history(json_file):
    """Load training history from JSON file"""
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def extract_metrics_data(training_history):
    """Extract metrics data for plotting"""
    epochs = []
    cf_losses = []
    kg_losses = []
    total_losses = []
    
    # Validation metrics
    precision_10 = []
    precision_20 = []
    precision_50 = []
    recall_10 = []
    recall_20 = []
    recall_50 = []
    ndcg_10 = []
    ndcg_20 = []
    ndcg_50 = []
    
    eval_epochs = []
    
    for entry in training_history:
        epoch = entry['epoch']
        epochs.append(epoch)
        
        # Loss data (available for all epochs)
        cf_loss = entry.get('cf_loss', 0)
        kg_loss = entry.get('kg_loss', 0)
        cf_losses.append(cf_loss)
        kg_losses.append(kg_loss)
        total_losses.append(cf_loss + kg_loss)
        
        # Validation metrics (only available for evaluation epochs)
        if 'validation_metrics' in entry:
            eval_epochs.append(epoch)
            metrics = entry['validation_metrics']
            precision_10.append(metrics.get('precision@10', 0))
            precision_20.append(metrics.get('precision@20', 0))
            precision_50.append(metrics.get('precision@50', 0))
            recall_10.append(metrics.get('recall@10', 0))
            recall_20.append(metrics.get('recall@20', 0))
            recall_50.append(metrics.get('recall@50', 0))
            ndcg_10.append(metrics.get('ndcg@10', 0))
            ndcg_20.append(metrics.get('ndcg@20', 0))
            ndcg_50.append(metrics.get('ndcg@50', 0))
    
    return {
        'epochs': epochs,
        'cf_losses': cf_losses,
        'kg_losses': kg_losses,
        'total_losses': total_losses,
        'eval_epochs': eval_epochs,
        'precision_10': precision_10,
        'precision_20': precision_20,
        'precision_50': precision_50,
        'recall_10': recall_10,
        'recall_20': recall_20,
        'recall_50': recall_50,
        'ndcg_10': ndcg_10,
        'ndcg_20': ndcg_20,
        'ndcg_50': ndcg_50
    }

def filter_every_n_epochs(data, n=10):
    """Filter data to show only every N epochs"""
    filtered_data = {}
    
    # Filter loss data (every N epochs)
    indices = [i for i, epoch in enumerate(data['epochs']) if epoch % n == 0 or epoch == 1]
    filtered_data['epochs'] = [data['epochs'][i] for i in indices]
    filtered_data['cf_losses'] = [data['cf_losses'][i] for i in indices]
    filtered_data['kg_losses'] = [data['kg_losses'][i] for i in indices]
    filtered_data['total_losses'] = [data['total_losses'][i] for i in indices]
    
    # Filter evaluation data (already sparse, but filter by N epochs)
    eval_indices = [i for i, epoch in enumerate(data['eval_epochs']) if epoch % n == 0 or epoch <= 10]
    filtered_data['eval_epochs'] = [data['eval_epochs'][i] for i in eval_indices]
    filtered_data['precision_10'] = [data['precision_10'][i] for i in eval_indices]
    filtered_data['precision_20'] = [data['precision_20'][i] for i in eval_indices]
    filtered_data['precision_50'] = [data['precision_50'][i] for i in eval_indices]
    filtered_data['recall_10'] = [data['recall_10'][i] for i in eval_indices]
    filtered_data['recall_20'] = [data['recall_20'][i] for i in eval_indices]
    filtered_data['recall_50'] = [data['recall_50'][i] for i in eval_indices]
    filtered_data['ndcg_10'] = [data['ndcg_10'][i] for i in eval_indices]
    filtered_data['ndcg_20'] = [data['ndcg_20'][i] for i in eval_indices]
    filtered_data['ndcg_50'] = [data['ndcg_50'][i] for i in eval_indices]
    
    return filtered_data

def plot_losses(data, save_path=None):
    """Plot training losses vs epochs"""
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(data['epochs'], data['cf_losses'], 'b-', marker='o', linewidth=2, markersize=4, label='CF Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Collaborative Filtering Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(2, 2, 2)
    plt.plot(data['epochs'], data['kg_losses'], 'r-', marker='s', linewidth=2, markersize=4, label='KG Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Knowledge Graph Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(2, 2, 3)
    plt.plot(data['epochs'], data['total_losses'], 'g-', marker='^', linewidth=2, markersize=4, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Total Loss (CF + KG)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.subplot(2, 2, 4)
    plt.plot(data['epochs'], data['cf_losses'], 'b-', marker='o', linewidth=2, markersize=3, label='CF Loss')
    plt.plot(data['epochs'], data['kg_losses'], 'r-', marker='s', linewidth=2, markersize=3, label='KG Loss')
    plt.plot(data['epochs'], data['total_losses'], 'g-', marker='^', linewidth=2, markersize=3, label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('All Losses Combined')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Loss plots saved to: {save_path}")
    
    plt.show()

def plot_metrics(data, save_path=None):
    """Plot validation metrics vs epochs"""
    if not data['eval_epochs']:
        print("⚠️  No evaluation data available yet")
        return
    
    plt.figure(figsize=(15, 10))
    
    # Precision plots
    plt.subplot(2, 3, 1)
    plt.plot(data['eval_epochs'], data['precision_10'], 'b-', marker='o', linewidth=2, markersize=4, label='Precision@10')
    plt.plot(data['eval_epochs'], data['precision_20'], 'r-', marker='s', linewidth=2, markersize=4, label='Precision@20')
    plt.plot(data['eval_epochs'], data['precision_50'], 'g-', marker='^', linewidth=2, markersize=4, label='Precision@50')
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.title('Precision@K (Validation)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, max(max(data['precision_10'], default=0), max(data['precision_20'], default=0), max(data['precision_50'], default=0)) * 1.1)
    
    # Recall plots
    plt.subplot(2, 3, 2)
    plt.plot(data['eval_epochs'], data['recall_10'], 'b-', marker='o', linewidth=2, markersize=4, label='Recall@10')
    plt.plot(data['eval_epochs'], data['recall_20'], 'r-', marker='s', linewidth=2, markersize=4, label='Recall@20')
    plt.plot(data['eval_epochs'], data['recall_50'], 'g-', marker='^', linewidth=2, markersize=4, label='Recall@50')
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title('Recall@K (Validation)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, max(max(data['recall_10'], default=0), max(data['recall_20'], default=0), max(data['recall_50'], default=0)) * 1.1)
    
    # NDCG plots
    plt.subplot(2, 3, 3)
    plt.plot(data['eval_epochs'], data['ndcg_10'], 'b-', marker='o', linewidth=2, markersize=4, label='NDCG@10')
    plt.plot(data['eval_epochs'], data['ndcg_20'], 'r-', marker='s', linewidth=2, markersize=4, label='NDCG@20')
    plt.plot(data['eval_epochs'], data['ndcg_50'], 'g-', marker='^', linewidth=2, markersize=4, label='NDCG@50')
    plt.xlabel('Epoch')
    plt.ylabel('NDCG')
    plt.title('NDCG@K (Validation)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.ylim(0, max(max(data['ndcg_10'], default=0), max(data['ndcg_20'], default=0), max(data['ndcg_50'], default=0)) * 1.1)
    
    # Combined precision plot
    plt.subplot(2, 3, 4)
    plt.plot(data['eval_epochs'], data['precision_10'], 'b-', marker='o', linewidth=3, markersize=5, label='Precision@10')
    plt.xlabel('Epoch')
    plt.ylabel('Precision@10')
    plt.title('Precision@10 (Key Metric)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Combined recall plot (early stopping metric)
    plt.subplot(2, 3, 5)
    plt.plot(data['eval_epochs'], data['recall_10'], 'r-', marker='s', linewidth=3, markersize=5, label='Recall@10')
    plt.xlabel('Epoch')
    plt.ylabel('Recall@10')
    plt.title('Recall@10 (Early Stopping Metric)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Best metrics summary
    plt.subplot(2, 3, 6)
    if data['precision_10'] and data['recall_10'] and data['ndcg_10']:
        best_epoch_idx = np.argmax(data['recall_10'])
        best_epoch = data['eval_epochs'][best_epoch_idx]
        
        metrics = ['Precision@10', 'Recall@10', 'NDCG@10']
        values = [
            data['precision_10'][best_epoch_idx],
            data['recall_10'][best_epoch_idx],
            data['ndcg_10'][best_epoch_idx]
        ]
        
        bars = plt.bar(metrics, values, color=['blue', 'red', 'green'], alpha=0.7)
        plt.ylabel('Metric Value')
        plt.title(f'Best Metrics (Epoch {best_epoch})')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{value:.4f}', ha='center', va='bottom')
    else:
        plt.text(0.5, 0.5, 'No evaluation data\navailable yet', 
                ha='center', va='center', transform=plt.gca().transAxes, fontsize=12)
        plt.title('Best Metrics Summary')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📈 Metric plots saved to: {save_path}")
    
    plt.show()

def main():
    """Main function to create training plots"""
    print("📊 KGAT TRAINING METRICS PLOTTER")
    print("=" * 40)
    
    # Find the most recent metric history file
    models_dir = Path("datasets/modified_dataset/trained_models")
    if not models_dir.exists():
        print("❌ Models directory not found!")
        return
    
    json_files = list(models_dir.glob("metric_history_*.json"))
    if not json_files:
        print("❌ No metric history files found!")
        return
    
    # Use the most recent file
    json_file = max(json_files, key=lambda f: f.stat().st_mtime)
    print(f"📁 Loading metrics from: {json_file}")
    
    # Load and process data
    try:
        data = load_training_history(json_file)
        print(f"✅ Loaded {len(data['training_history'])} epoch records")
        
        # Extract metrics
        metrics_data = extract_metrics_data(data['training_history'])
        print(f"   📈 Loss data: {len(metrics_data['epochs'])} epochs")
        print(f"   📊 Evaluation data: {len(metrics_data['eval_epochs'])} epochs")
        
        # Filter to show every 10 epochs
        filtered_data = filter_every_n_epochs(metrics_data, n=10)
        print(f"   🔍 Filtered to show every 10 epochs")
        print(f"   📉 Plotting {len(filtered_data['epochs'])} loss points")
        print(f"   📊 Plotting {len(filtered_data['eval_epochs'])} metric points")
        
        # Create output directory
        plots_dir = models_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Generate plots
        print("\n📊 Generating loss plots...")
        loss_save_path = plots_dir / "training_losses.png"
        plot_losses(filtered_data, save_path=loss_save_path)
        
        print("📈 Generating metric plots...")
        metrics_save_path = plots_dir / "validation_metrics.png"
        plot_metrics(filtered_data, save_path=metrics_save_path)
        
        # Print summary
        if filtered_data['eval_epochs']:
            latest_epoch = filtered_data['eval_epochs'][-1]
            latest_recall = filtered_data['recall_10'][-1]
            best_recall_idx = np.argmax(filtered_data['recall_10'])
            best_epoch = filtered_data['eval_epochs'][best_recall_idx]
            best_recall = filtered_data['recall_10'][best_recall_idx]
            
            print(f"\n📈 TRAINING SUMMARY:")
            print(f"   Current epoch: {max(metrics_data['epochs'])}")
            print(f"   Latest evaluation epoch: {latest_epoch}")
            print(f"   Latest Recall@10: {latest_recall:.4f}")
            print(f"   Best Recall@10: {best_recall:.4f} (epoch {best_epoch})")
            
            # Early stopping analysis
            epochs_since_best = latest_epoch - best_epoch
            print(f"   Epochs since best: {epochs_since_best}")
            if epochs_since_best >= 50:  # 10 epochs * 5 evaluation intervals
                print("   ⚠️  Consider stopping soon (no improvement)")
            elif epochs_since_best >= 25:
                print("   ⏰ Close to early stopping threshold")
            else:
                print("   ✅ Training progressing well")
        
        print(f"\n✅ Plots saved to: {plots_dir}")
        
    except Exception as e:
        print(f"❌ Error processing metrics: {e}")

if __name__ == "__main__":
    main()
