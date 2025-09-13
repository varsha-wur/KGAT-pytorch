# KGAT Safety-Aware Movie Recommendation System

*Updated: September 13, 2025*

## Overview

This code is adapted from the implementation at https://github.com/LunaBlack/KGAT-pytorch/tree/master for the paper >Xiang Wang, Xiangnan He, Yixin Cao, Meng Liu and Tat-Seng Chua (2019). KGAT: Knowledge Graph Attention Network for Recommendation.

This repository implements a Knowledge Graph Attention Network (KGAT) based movie recommendation system with ELSA(Ethical, Legal, Societal Aspects)-penalty-based filtering, complex  network metric based re-ranking and a hybrid approach of ELSA-filtering and complex network metrics based re-ranking. The system focuses on age-appropriate movie recommendations as ELSA-compliant recommendations.

### Key Features

- **KGAT Base Model**: Graph attention network for knowledge-aware recommendations
- **3 Reranking Modules**: CNM, ELSA Filter, and Hybrid approaches for ELSA-compliant reranking
- **LLM-Based Explanations**: ELSA-Compliance/Age-appropriateness explanations using Large Language Models
- **Comprehensive Evaluation**: Batch processing with statistical significance testing on under-18 users from the MovieLens 1M dataset.

---

## 🚀 Quick Start

### Prerequisites

- **For LLM Explanations**: Groq API key 

### Installation

dependencies in : requirements.txt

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
**Complex Network Metrics based reranking**

```bash
python CNM_RR_Final.py
```

**Features:**
- Network centrality metrics (degree, betweenness, closeness, etc)
- User-centric knowledge graph analysis
- Statistical significance testing
- Detailed before/after comparisons

### Module 2: ELSA Filter (`ELSA_FILTER_reranker-wstats.py`)
**ELSA-Penalty based filtering for age-appropriate recommendations**

```bash
python ELSA_FILTER_reranker-wstats.py
```

**Features:**
- Top-5 safety guarantee (ELSA-Penalty ≤ 0.65)
- Inappropriate content filtering
- Age-group specific evaluation
- Interactive examples and batch processing

### Module 3: Hybrid Reranker (`HYBRID_RR_Final.py`)
**Combined CNM + ELSA approach for optimal compliance-performance balance**

```bash
python HYBRID_RR_Final.py
```

**Features:**
- Sequential ELSA-filtering followed by CNM re-ranking

### Module 4: LLM-Based Explanations (`llm_explanation/`)
**Generate ELSA-compliance/age-appropriateness explanations using Large Language Models**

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
2. **ELSA Metrics**: ELSA-Penalty, ELSA-nDCG, #ELSA Violations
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

