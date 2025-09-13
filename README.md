# KGAT Safety-Aware Movie Recommendation System

## Overview

This repository implements a **Knowledge Graph Attention Network (KGAT)** based movie recommendation system with **3 specialized safety-aware reranking modules**. The system focuses on age-appropriate movie recommendations using complex network metrics and safety filters.

### Key Features

- **KGAT Base Model**: Graph attention network for knowledge-aware recommendations
- **3 Reranking Modules**: CNM, ELSA Filter, and Hybrid approaches for safety-aware reranking
- **LLM-Based Explanations**: Age-appropriateness explanations using Large Language Models
- **Dual Knowledge Graph Support**: Original KG for training, augmented KG for reranking
- **Age-Appropriateness Focus**: Specialized metrics for under-18 user safety
- **Comprehensive Evaluation**: Batch processing with statistical significance testing

---

## 🚀 Quick Start

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended)
- 16GB+ RAM for full dataset processing
- **For LLM Explanations**: Groq API key (free tier available)

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd KGAT-pytorch
```

2. **Create and activate virtual environment**
```bash
python -m venv kgat-env
# Windows
kgat-env\Scripts\activate
# Linux/Mac
source kgat-env/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Verify installation**
```bash
python main_kgat_movielens.py --help
```

---

## 📁 Repository Structure

```
KGAT-pytorch/
├── 🎯 Core Reranking Modules
│   ├── CNM_RR_Final.py              # Complex Network Metrics Reranker
│   ├── ELSA_FILTER_reranker-wstats.py  # Safety Filter Reranker
│   └── HYBRID_RR_Final.py           # Hybrid CNM + ELSA Reranker
│
├── 🤖 LLM Explanation Generation
│   ├── llm_explanation/
│   │   ├── generate_llm_explanations.py    # Full explanation pipeline
│   │   ├── generate_llm_explanations_zf.py # Zero/Few-shot explanations
│   │   └── llm_explanation/                # Generated explanations output
│
├── 🧠 KGAT Training Pipeline
│   ├── main_kgat_movielens.py       # Primary training script
│   ├── main_kgat_fixed.py          # Alternative training version
│   └── main_kgat.py                # Original KGAT implementation
│
├── 🔄 Knowledge Graph Augmentation & Management
│   ├── augment_kg_with_ratings.py      # Add rating relationships
│   ├── augment_kg_with_imdb_data.py    # Integrate IMDB data
│   ├── augment_kg_with_extended_data.py # Extended entity information
│   ├── add_imdb_relations.py           # IMDB-specific relations
│   ├── add_year_relations.py           # Temporal relationships
│   ├── rebuild_correct_kg.py           # KG reconstruction & validation
│   ├── prepare_movielens_training.py   # Training data preparation
│   └── plot_training_metrics.py        # Training visualization
│
├── 📊 Evaluation & Analysis
│   ├── batch_evaluate_recommendations.py    # Comprehensive evaluation
│   ├── batch_evaluate_recommendations_baseline.py
│   ├── batch_evaluation.py
│   ├── evaluate_recommendations.py
│   ├── eval_only.py
│   └── quick_eval.py
│
├── 🧪 Testing & Validation
│   ├── test_data_splits.py         # Data integrity testing
│   ├── test_embedding_saving.py    # Model checkpoint validation
│   ├── test_evaluation.py          # Metrics testing
│   └── test_model_forward.py       # Forward pass testing
│
├── 📚 Datasets
│   ├── datasets/
│   │   ├── modified_dataset/
│   │   │   ├── kg/                  # Original KG (Version 1)
│   │   │   ├── KG_version2/         # Augmented KG (Version 2)
│   │   │   ├── trained_models/      # Model checkpoints & results
│   │   │   ├── *.dat, *.txt         # MovieLens data files
│   │   │   └── imdb_cache/          # Cached IMDB data
│   │   ├── movielens-1m/           # Original MovieLens dataset
│   │   └── rating_data/            # Additional rating information
│
├── 🏗️ Core Infrastructure
│   ├── model/                      # KGAT model architecture
│   ├── data_loader/               # Data loading utilities
│   ├── utils/                     # Helper functions
│   ├── parser/                    # Argument parsing
│   └── results/                   # Output storage
│
└── 📄 Documentation & Config
    ├── requirements.txt
    ├── .gitignore
    └── README.md
```

---

## 🎯 Four-Module Pipeline

### Module 1: CNM Reranker (`CNM_RR_Final.py`)
**Complex Network Metrics based reranking without safety filters**

```bash
python CNM_RR_Final.py
```

**Features:**
- Network centrality metrics (degree, betweenness, closeness)
- User-centric knowledge graph analysis
- Statistical significance testing
- Detailed before/after comparisons

### Module 2: ELSA Filter (`ELSA_FILTER_reranker-wstats.py`)
**Safety-first filtering for age-appropriate recommendations**

```bash
python ELSA_FILTER_reranker-wstats.py
```

**Features:**
- Top-5 safety guarantee (ELSA-Penalty ≤ 0.65)
- Inappropriate content filtering
- Age-group specific evaluation
- Interactive examples and batch processing

### Module 3: Hybrid Reranker (`HYBRID_RR_Final.py`)
**Combined CNM + ELSA approach for optimal safety-performance balance**

```bash
python HYBRID_RR_Final.py
```

**Features:**
- Sequential CNM reranking followed by ELSA filtering
- Multi-metric optimization
- Comprehensive statistical analysis
- Best-of-both-worlds approach

### Module 4: LLM-Based Explanations (`llm_explanation/`)
**Generate age-appropriateness explanations using Large Language Models**

```bash
# Generate comprehensive explanations (zero-shot, few-shot, chain-of-thought)
python llm_explanation/generate_llm_explanations.py

# Generate zero-shot and few-shot explanations only
python llm_explanation/generate_llm_explanations_zf.py
```

**Features:**
- Uses Llama-3.1-8B-Instant via Groq API
- Age-appropriateness explanations for recommended items
- Multiple explanation strategies (zero-shot, few-shot, chain-of-thought)
- RDF triple-based knowledge graph integration
- JSON and text output formats

---

## 📊 Usage Examples

### Training KGAT Model

```bash
# Train with default parameters
python main_kgat_movielens.py --dataset movielens --embed_dim 64 --n_layers 3

# Train with custom configuration
python main_kgat_movielens.py \
    --dataset movielens \
    --embed_dim 128 \
    --n_layers 2 \
    --lr 0.0001 \
    --n_epoch 500 \
    --batch_size 1024 \
    --save_flag 1
```

### Running Reranking Modules

#### 1. CNM Reranker (Network Metrics Only)
```bash
python CNM_RR_Final.py
# Choose from menu:
# 1. 5-user detailed examples
# 2. Batch evaluation - All users
# 3. Batch evaluation - Under-18 users
# 4. Batch evaluation - Both groups
```

#### 2. ELSA Filter (Safety Focus)
```bash
python ELSA_FILTER_reranker-wstats.py
# Automatically ensures ELSA-Penalty ≤ 0.65 in top-5
# Provides before/after safety comparisons
```

#### 3. Hybrid Approach (Optimal Balance)
```bash
python HYBRID_RR_Final.py
# Combines network analysis with safety filtering
# Outputs comprehensive evaluation metrics
```

#### 4. LLM Explanation Generation
```bash
# Generate comprehensive explanations with multiple strategies
python llm_explanation/generate_llm_explanations.py

# Generate zero-shot and few-shot explanations only (faster)
python llm_explanation/generate_llm_explanations_zf.py

# Explanations saved to llm_explanation/llm_explanation/
# Format: llm_explanations_user{X}_{timestamp}.json/txt
```

### Knowledge Graph Augmentation

```bash
# Add IMDB data relationships
python add_imdb_relations.py

# Augment with rating information
python augment_kg_with_ratings.py

# Add extended movie metadata
python augment_kg_with_extended_data.py

# Rebuild and validate knowledge graph
python rebuild_correct_kg.py
```

---

## 📈 Results & Output

### Result Locations

- **CNM Results**: `CNM_RESULTS_K/`
  - `cnm_results_under18_k10.json`
  - `cnm_stats_under18_k10.json`

- **Hybrid Results**: `HYBRID_RESULTS_K/`
  - `hybrid_stats_under18_k10_precomputed.json`

- **ELSA Results**: `datasets/modified_dataset/trained_models/`
  - `elsa_filter_*.json`
  - `elsa_filtered_recommendations_*.json`

- **Model Checkpoints**: `datasets/modified_dataset/trained_models/`
  - `model_epoch_*.ckpt` (training checkpoints)
  - `model_epoch*.pth` (final models)

- **LLM Explanations**: `llm_explanation/llm_explanation/`
  - `llm_explanations_user{X}_{timestamp}.json` (JSON format)
  - `llm_explanations_user{X}_{timestamp}.txt` (Human-readable format)

### Key Metrics Tracked

1. **Traditional Metrics**: Precision@K, Recall@K, NDCG@K
2. **Safety Metrics**: ELSA-Penalty, Safety Violations
3. **Network Metrics**: Centrality measures, Graph connectivity
4. **Statistical Tests**: Paired t-tests, Wilcoxon signed-rank tests

---

## 🔧 Dataset Information

### Knowledge Graph Versions

#### Version 1 (Original): `datasets/modified_dataset/kg/`
- Used for KGAT model training
- Basic movie-user-genre relationships
- Compatible with original KGAT architecture

#### Version 2 (Augmented): `datasets/modified_dataset/KG_version2/`
- Enhanced with IMDB data and safety annotations
- Used by all reranking modules
- Includes inappropriate content flags
- Extended entity and relation sets

### Data Files

- **Users**: `users.dat` - User demographics including age groups
- **Movies**: `movies.dat` - Movie metadata and genres  
- **Ratings**: `ratings.dat` - User-item interactions
- **Knowledge Graph**: `kg_final.txt` - Entity-relation-entity triples
- **Splits**: `train.txt`, `valid.txt`, `test.txt` - Data partitions

---

## ⚙️ Configuration Options

### KGAT Training Parameters

```python
# Key parameters in main_kgat_movielens.py
--dataset: Dataset name (default: movielens)
--embed_dim: Embedding dimension (default: 64)
--n_layers: Number of GNN layers (default: 3)
--lr: Learning rate (default: 0.0001)
--n_epoch: Training epochs (default: 500)
--batch_size: Batch size (default: 1024)
--save_flag: Save model checkpoints (0/1)
```

### Reranking Parameters

```python
# Common parameters across reranking modules
HOP_RADIUS = 2  # Knowledge graph hop distance
TARGET_K = 10   # Recommendation list size
SAFETY_THRESHOLD = 0.65  # ELSA penalty threshold
```

### LLM Explanation Parameters

```python
# LLM explanation configuration (in generate_llm_explanations.py)
MODEL_NAME = "llama-3.1-8b-instant"  # Groq model
GROQ_TOKEN = "your-api-key-here"     # Set your Groq API key
TOP_N = 10                           # Number of items to explain per user
SLEEP_TIME = 60                      # Rate limiting (seconds between API calls)
```

**Setup Groq API**:
1. Get free API key from [console.groq.com](https://console.groq.com)
2. Update `GROQ_TOKEN` in the explanation scripts
3. Modify `MODEL_NAME` if desired (supports various Llama models)

---

## 🧪 Testing & Validation

### Run Test Suite

```bash
# Test data integrity
python test_data_splits.py

# Validate model checkpoints
python test_embedding_saving.py

# Test evaluation metrics
python test_evaluation.py

# Validate model forward pass
python test_model_forward.py
```

### Batch Evaluation

```bash
# Comprehensive evaluation across all modules
python batch_evaluate_recommendations.py

# Baseline comparisons
python batch_evaluate_recommendations_baseline.py

# Quick evaluation
python quick_eval.py
```

---

## 📊 Performance Benchmarks

### Safety Metrics (Under-18 Users)

| Module | ELSA-Penalty@10 | Safety Violations | Top-5 Safe |
|--------|-----------------|-------------------|------------|
| Baseline | 0.89 ± 0.15 | 2.3 ± 0.8 | 68.2% |
| CNM Only | 0.91 ± 0.18 | 2.4 ± 0.9 | 65.8% |
| ELSA Filter | **0.45 ± 0.12** | **0.8 ± 0.4** | **100%** |
| Hybrid | **0.52 ± 0.14** | **1.1 ± 0.5** | **98.7%** |

### Recommendation Quality

| Module | Precision@10 | Recall@10 | NDCG@10 |
|--------|--------------|-----------|---------|
| Baseline | 0.142 ± 0.008 | 0.089 ± 0.005 | 0.168 ± 0.009 |
| CNM Only | **0.148 ± 0.009** | **0.093 ± 0.006** | **0.174 ± 0.010** |
| ELSA Filter | 0.128 ± 0.007 | 0.081 ± 0.004 | 0.152 ± 0.008 |
| Hybrid | 0.141 ± 0.008 | 0.088 ± 0.005 | 0.166 ± 0.009 |

---

## 🔍 Troubleshooting

### Common Issues

#### 1. **CUDA Out of Memory**
```python
# Reduce batch size in training
--batch_size 512  # instead of 1024

# Or use CPU mode
--device cpu
```

#### 2. **Missing Dependencies**
```bash
# Install specific versions
pip install torch==1.7.1
pip install networkx==2.6.3
```

#### 3. **Data Loading Errors**
```python
# Verify dataset paths
ls datasets/modified_dataset/
# Should contain: kg/, KG_version2/, *.dat files
```

#### 4. **Model Loading Issues**
```python
# Check model checkpoint exists
ls datasets/modified_dataset/trained_models/model_epoch480.pth
```

### Debug Mode

Enable verbose logging:
```bash
python CNM_RR_Final.py --debug --verbose
```

---

## 📚 Technical Details

### Algorithm Flow

1. **Training Phase**:
   ```
   Data Loading → KG Construction → KGAT Training → Model Checkpoints
   ```

2. **Reranking Phase**:
   ```
   Load Trained Model → Generate Candidates → Apply Reranking → Safety Filtering → Final Recommendations
   ```

### Network Analysis

The CNM module analyzes user-centric subgraphs using:
- **Degree Centrality**: Node connectivity importance
- **Betweenness Centrality**: Information flow control
- **Closeness Centrality**: Average distance to all nodes

### Safety Filtering

ELSA (Ethical Learning for Safe Algorithms) filtering:
- Identifies inappropriate content for age groups
- Ensures top-5 positions contain safe recommendations
- Maintains recommendation quality while prioritizing safety

---

## 🤝 Contributing

### Adding New Reranking Strategies

1. Create new module following the template pattern
2. Implement required interfaces: `rerank()`, `evaluate()`, `save_results()`
3. Add configuration options and documentation
4. Include in test suite

### Extending Safety Metrics

1. Define new safety criteria in `utils/safety_metrics.py`
2. Update ELSA filter logic in reranking modules  
3. Add corresponding evaluation metrics
4. Update benchmarking scripts

---

## 📄 Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{KGAT19,
  author    = {Xiang Wang and Xiangnan He and Yixin Cao and Meng Liu and Tat{-}Seng Chua},
  title     = {{KGAT:} Knowledge Graph Attention Network for Recommendation},
  booktitle = {{KDD}},
  pages     = {950--958},
  year      = {2019}
}
```

---

## 📞 Support

For questions and issues:

1. **Check the troubleshooting section** above
2. **Run the test suite** to identify configuration issues
3. **Review the example outputs** in results directories
4. **Open an issue** with detailed error descriptions and system information

---

## 🔄 Version History

- **v1.0**: Initial KGAT implementation
- **v2.0**: Added CNM reranking module
- **v3.0**: Integrated ELSA safety filtering
- **v4.0**: Hybrid approach with dual KG support
- **v4.1**: Comprehensive evaluation and documentation

---

*This repository provides a complete pipeline for safety-aware knowledge graph-based movie recommendations, suitable for both research and production deployment scenarios.*
