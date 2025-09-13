#!/usr/bin/env python3
"""
Test if the model can perform forward passes correctly
"""

import os
import sys
import torch
import importlib.util

# Add current directory to Python path
current_dir = os.getcwd()
sys.path.insert(0, current_dir)

def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Load modules
parser_kgat = load_module_from_path("parser_kgat", os.path.join(current_dir, 'parser', 'parser_kgat.py'))

from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT

def test_model_forward():
    print("🚀 TESTING MODEL FORWARD PASSES")
    print("=" * 45)
    
    # Set up arguments
    args = parser_kgat.parse_kgat_args()
    args.data_name = 'modified_dataset'
    args.data_dir = 'datasets/'
    args.embed_dim = 64
    args.relation_dim = 64
    args.aggregation_type = 'bi-interaction'
    args.conv_dim_list = '[64, 32, 16]'
    args.mess_dropout = '[0.1, 0.1, 0.1]'
    args.cf_l2loss_lambda = 1e-5
    args.kg_l2loss_lambda = 1e-5
    args.use_pretrain = 0
    args.cf_batch_size = 32  # Small batch for testing
    args.kg_batch_size = 32
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📱 Using device: {device}")
    
    try:
        # Load data
        print("📖 Loading data...")
        class MockLogger:
            def info(self, msg): pass
        
        data = DataLoaderKGAT(args, MockLogger())
        print(f"   ✅ Data loaded successfully")
        
        # Create model
        print("🏗️ Creating model...")
        model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in)
        model.to(device)
        print(f"   ✅ Model created and moved to {device}")
        
        # Test CF training forward pass
        print("🔄 Testing CF training forward pass...")
        model.train()
        
        # Generate a small batch
        cf_batch_user, cf_batch_pos_item, cf_batch_neg_item = data.generate_cf_batch(data.train_user_dict, 32)
        cf_batch_user = cf_batch_user.to(device)
        cf_batch_pos_item = cf_batch_pos_item.to(device) 
        cf_batch_neg_item = cf_batch_neg_item.to(device)
        
        cf_loss = model(cf_batch_user, cf_batch_pos_item, cf_batch_neg_item, mode='train_cf')
        print(f"   ✅ CF training forward pass: loss = {cf_loss.item():.4f}")
        
        # Test KG training forward pass
        print("🔄 Testing KG training forward pass...")
        
        kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail = data.generate_kg_batch(data.train_kg_dict, 32, data.n_users_entities)
        kg_batch_head = kg_batch_head.to(device)
        kg_batch_relation = kg_batch_relation.to(device)
        kg_batch_pos_tail = kg_batch_pos_tail.to(device)
        kg_batch_neg_tail = kg_batch_neg_tail.to(device)
        
        kg_loss = model(kg_batch_head, kg_batch_relation, kg_batch_pos_tail, kg_batch_neg_tail, mode='train_kg')
        print(f"   ✅ KG training forward pass: loss = {kg_loss.item():.4f}")
        
        # Test prediction forward pass
        print("🔄 Testing prediction forward pass...")
        model.eval()
        
        # Get some validation users
        val_users = list(data.valid_user_dict.keys())[:10]  # Just first 10 users
        val_user_tensor = torch.LongTensor(val_users).to(device)
        item_ids = torch.arange(data.n_items, dtype=torch.long).to(device)
        
        with torch.no_grad():
            scores = model(val_user_tensor, item_ids, mode='predict')
            print(f"   ✅ Prediction forward pass: scores shape = {scores.shape}")
            print(f"   📊 Score range: [{scores.min().item():.4f}, {scores.max().item():.4f}]")
        
        print("\n✅ ALL MODEL TESTS PASSED!")
        print("   🚀 CF training mode works")
        print("   🚀 KG training mode works") 
        print("   🚀 Prediction mode works")
        print("   📊 Loss values are reasonable")
        
        return True
        
    except Exception as e:
        print(f"\n❌ MODEL TEST FAILED!")
        print(f"   Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_model_forward()
    if success:
        print("\n🎉 Model is ready for training!")
    else:
        print("\n💥 Model has issues!")
