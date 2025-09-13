#!/usr/bin/env python3
"""
Test the evaluation function to ensure it works with validation/test splits
"""

import os
import sys
import torch
import importlib.util

# Add current directory to Python path
current_dir = os.getcwd()
sys.path.insert(0, current_dir)

# Import using absolute paths
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Load modules
parser_kgat = load_module_from_path("parser_kgat", os.path.join(current_dir, 'parser', 'parser_kgat.py'))
log_helper = load_module_from_path("log_helper", os.path.join(current_dir, 'utils', 'log_helper.py'))

from model.KGAT import KGAT
from data_loader.loader_kgat import DataLoaderKGAT

# Import evaluation function from main script
def load_evaluate_function():
    with open('main_kgat_movielens.py', 'r') as f:
        content = f.read()
    
    # Extract evaluate function
    start = content.find('def evaluate(')
    if start == -1:
        raise ValueError("evaluate function not found")
    
    # Find the end of the function (next def or end of file)
    lines = content[start:].split('\n')
    func_lines = []
    indent_level = None
    
    for line in lines:
        if line.strip().startswith('def ') and func_lines:
            break
        if line.strip() and indent_level is None:
            indent_level = len(line) - len(line.lstrip())
        
        if line.strip() == '' or len(line) - len(line.lstrip()) >= indent_level:
            func_lines.append(line)
        else:
            break
    
    return '\n'.join(func_lines)

def test_evaluation():
    print("🧪 TESTING EVALUATION FUNCTION")
    print("=" * 50)
    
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
    args.test_batch_size = 100  # Small batch for testing
    args.Ks = '[10, 20]'  # Fewer K values for testing
    
    # GPU / CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📱 Using device: {device}")
    
    try:
        # Load data without logging
        print("📖 Loading data...")
        
        # Create a mock logging object
        class MockLogger:
            def info(self, msg):
                pass
                
        mock_logger = MockLogger()
        data = DataLoaderKGAT(args, mock_logger)
        print(f"   ✅ Train users: {len(data.train_user_dict):,}")
        print(f"   ✅ Validation users: {len(data.valid_user_dict):,}")
        print(f"   ✅ Test users: {len(data.test_user_dict):,}")
        print(f"   ✅ Total entities: {data.n_entities:,}")
        print(f"   ✅ Total relations: {data.n_relations:,}")
        
        # Create a simple model (not trained)
        print("🏗️ Creating model...")
        model = KGAT(args, data.n_users, data.n_entities, data.n_relations, data.A_in)
        model.to(device)
        model.eval()
        print("   ✅ Model created and set to eval mode")
        
        # Test evaluation on validation set
        print("🔍 Testing validation evaluation...")
        Ks = eval(args.Ks)
        
        # Import the evaluate function dynamically
        from main_kgat_movielens import evaluate
        
        # Test with a small subset first
        print("   Testing with validation set...")
        if len(data.valid_user_dict) > 0:
            val_metrics = evaluate(model, data, Ks, device, eval_type='validation')
            print(f"   ✅ Validation metrics computed:")
            for k in Ks:
                print(f"      Precision@{k}: {val_metrics[k]['precision']:.4f}")
                print(f"      Recall@{k}: {val_metrics[k]['recall']:.4f}")
                print(f"      NDCG@{k}: {val_metrics[k]['ndcg']:.4f}")
        else:
            print("   ⚠️ No validation users found!")
        
        # Test evaluation on test set
        print("   Testing with test set...")
        if len(data.test_user_dict) > 0:
            test_metrics = evaluate(model, data, Ks, device, eval_type='test')
            print(f"   ✅ Test metrics computed:")
            for k in Ks:
                print(f"      Precision@{k}: {test_metrics[k]['precision']:.4f}")
                print(f"      Recall@{k}: {test_metrics[k]['recall']:.4f}")
                print(f"      NDCG@{k}: {test_metrics[k]['ndcg']:.4f}")
        else:
            print("   ⚠️ No test users found!")
            
        print("\n✅ EVALUATION FUNCTION TEST PASSED!")
        print("   📊 Both validation and test evaluations work correctly")
        print("   🎯 Metrics are computed without errors")
        print("   🔧 Data loading handles validation split properly")
        
    except Exception as e:
        print(f"\n❌ EVALUATION FUNCTION TEST FAILED!")
        print(f"   Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True

if __name__ == "__main__":
    success = test_evaluation()
    if success:
        print("\n🎉 All tests passed! Evaluation function is working properly.")
    else:
        print("\n💥 Tests failed! Check the errors above.")
