#!/usr/bin/env python3
"""
Test script to verify that trained embeddings are properly saved and can be loaded
"""

import torch
import os
import sys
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

def test_embedding_saving():
    print("🧪 TESTING EMBEDDING SAVING AND LOADING")
    print("=" * 50)
    
    # Parse arguments (minimal setup)
    args = parser_kgat.parse_kgat_args()
    args.data_name = 'modified_dataset'
    args.data_dir = 'datasets/'
    args.embed_dim = 64
    args.relation_dim = 64
    args.aggregation_type = 'bi-interaction'
    args.conv_dim_list = '[64, 32, 16]'
    args.mess_dropout = '[0.1, 0.1, 0.1]'
    args.use_pretrain = 0
    
    # Load data
    print("📖 Loading data...")
    
    # Create a simple mock logger to avoid None issues
    class MockLogger:
        def info(self, msg): pass
        def debug(self, msg): pass
        def warning(self, msg): pass
        def error(self, msg): pass
    
    mock_logger = MockLogger()
    data = DataLoaderKGAT(args, mock_logger)
    
    # Create model
    print("🏗️  Creating KGAT model...")
    model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in)
    
    # Get initial embeddings
    print("📊 Checking initial embeddings...")
    initial_user_entity_embed = model.entity_user_embed.weight.data.clone()
    initial_relation_embed = model.relation_embed.weight.data.clone()
    
    print(f"   ✅ User/Entity embeddings shape: {initial_user_entity_embed.shape}")
    print(f"   ✅ Relation embeddings shape: {initial_relation_embed.shape}")
    print(f"   ✅ User/Entity embedding sample: {initial_user_entity_embed[0, :5]}")
    print(f"   ✅ Relation embedding sample: {initial_relation_embed[0, :5]}")
    
    # Simulate some training by modifying embeddings
    print("🎯 Simulating training (modifying embeddings)...")
    with torch.no_grad():
        model.entity_user_embed.weight.data += 0.1  # Add small values to simulate training
        model.relation_embed.weight.data += 0.05
    
    modified_user_entity_embed = model.entity_user_embed.weight.data.clone()
    modified_relation_embed = model.relation_embed.weight.data.clone()
    
    print(f"   ✅ Modified User/Entity embedding sample: {modified_user_entity_embed[0, :5]}")
    print(f"   ✅ Modified Relation embedding sample: {modified_relation_embed[0, :5]}")
    
    # Save model
    save_dir = 'datasets/modified_dataset/trained_models/'
    os.makedirs(save_dir, exist_ok=True)
    test_model_path = os.path.join(save_dir, 'test_model.ckpt')
    
    print("💾 Saving model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': 999,
        'test_info': 'This is a test save'
    }, test_model_path)
    
    print(f"   ✅ Model saved to: {test_model_path}")
    
    # Create a new model instance
    print("🔄 Creating new model instance...")
    new_model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in)
    
    # Check that new model has different (random) weights
    new_initial_embed = new_model.entity_user_embed.weight.data.clone()
    print(f"   ✅ New model User/Entity embedding sample: {new_initial_embed[0, :5]}")
    
    # Load the saved state
    print("📥 Loading saved model state...")
    checkpoint = torch.load(test_model_path, map_location='cpu')
    new_model.load_state_dict(checkpoint['model_state_dict'])
    
    # Verify embeddings match
    loaded_user_entity_embed = new_model.entity_user_embed.weight.data.clone()
    loaded_relation_embed = new_model.relation_embed.weight.data.clone()
    
    print(f"   ✅ Loaded User/Entity embedding sample: {loaded_user_entity_embed[0, :5]}")
    print(f"   ✅ Loaded Relation embedding sample: {loaded_relation_embed[0, :5]}")
    
    # Verify they match the modified embeddings
    user_entity_match = torch.allclose(modified_user_entity_embed, loaded_user_entity_embed, atol=1e-6)
    relation_match = torch.allclose(modified_relation_embed, loaded_relation_embed, atol=1e-6)
    
    print("\n🔍 VERIFICATION RESULTS:")
    print(f"   User/Entity embeddings match: {'✅ YES' if user_entity_match else '❌ NO'}")
    print(f"   Relation embeddings match: {'✅ YES' if relation_match else '❌ NO'}")
    
    # Check what's actually in the state dict
    print("\n📋 MODEL STATE DICT CONTENTS:")
    for key, tensor in new_model.state_dict().items():
        print(f"   {key}: {tensor.shape}")
    
    # Clean up test file
    if os.path.exists(test_model_path):
        os.remove(test_model_path)
        print(f"\n🧹 Cleaned up test file: {test_model_path}")
    
    if user_entity_match and relation_match:
        print("\n✅ SUCCESS: All embeddings are properly saved and loaded!")
        return True
    else:
        print("\n❌ FAILURE: Embeddings were not properly saved/loaded!")
        return False

if __name__ == "__main__":
    success = test_embedding_saving()
    sys.exit(0 if success else 1)
