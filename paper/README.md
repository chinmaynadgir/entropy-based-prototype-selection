# Entropy-Based Data Pruning for Efficient Vector Search

## Authors
- Chinmay Nadgir (cnadgir@ucsd.edu)
- Pradyumna Sripada (prsripada@ucsd.edu)

Halıcıoğlu Data Science Institute, University of California, San Diego

## Overview

This repository contains code and experiments for our paper on entropy-based prototype selection for vector search optimization. We show that **low-entropy points (class centers) dramatically outperform high-entropy points (decision boundaries)** for nearest-neighbor retrieval, with implications for vector database optimization and RAG systems.

## Key Findings

1. **Low-entropy selection beats random by 1-5%** at small prototype budgets
2. **High-entropy selection fails catastrophically** (31% vs 89% at M=1000 on MNIST)
3. **Raw pixels outperform ResNet on MNIST** (ResNet trained on ImageNet, not digits)
4. **Results generalize** from MNIST to CIFAR-10 (4-5% improvement over random)

## Repository Structure

```
arxiv_submission/
├── README.md                           # This file
├── main.tex                            # LaTeX paper (ICML 2025 format)
├── prototype_selection.py              # Core module with selection algorithms
├── prototype_selection_modern.ipynb    # Full experiments with ResNet embeddings
└── figures/                            # Generated figures (after running notebook)
    ├── fig1_representation_comparison.pdf
    ├── fig2_entropy_distribution.pdf
    ├── fig3_compression_tradeoff.pdf
    ├── fig4_hybrid_ratio.pdf
    └── fig5_cifar10_results.pdf
```

## Quick Start

### Requirements

```bash
pip install numpy scipy scikit-learn matplotlib seaborn torch torchvision
```

### Run Experiments

1. **Quick demo (raw pixels only):**
```bash
python prototype_selection.py
```

2. **Full experiments with neural embeddings:**
```bash
jupyter notebook prototype_selection_modern.ipynb
```

### Key Functions

```python
from prototype_selection import (
    compute_entropy_scores,  # Compute local label entropy
    select_prototypes,       # Select M prototypes by strategy
    evaluate_prototypes,     # Evaluate 1-NN accuracy
    run_experiments          # Full experimental suite
)
```

## Selection Strategies

| Strategy | Description | Performance |
|----------|-------------|-------------|
| `random` | Uniform random sampling | Baseline |
| `low_entropy` | Lowest entropy, class-balanced | **Best** |
| `high_entropy` | Highest entropy (boundaries) | Worst |
| `hybrid` | 70% low + 30% high | Intermediate |

## Results Summary

### MNIST (Raw Pixels, 784-dim)

| M | Random | Low Entropy | High Entropy | Compression |
|---|--------|-------------|--------------|-------------|
| 500 | 84.8% | **86.3%** | 24.6% | 120× |
| 1,000 | 88.0% | **89.2%** | 30.8% | 60× |
| 5,000 | **93.6%** | 93.3% | 58.8% | 12× |
| 10,000 | **94.9%** | 94.4% | 91.9% | 6× |

### MNIST (ResNet18 Embeddings, 512-dim)

| M | Random | Low Entropy | High Entropy | Compression |
|---|--------|-------------|--------------|-------------|
| 500 | 83.8% | **85.7%** | 19.1% | 120× |
| 1,000 | 86.8% | **87.7%** | 25.8% | 60× |
| 5,000 | 92.2% | **92.5%** | 51.7% | 12× |

### CIFAR-10 (ResNet18 Embeddings)

| M | Random | Low Entropy | High Entropy | Compression |
|---|--------|-------------|--------------|-------------|
| 1,000 | 66.8% | **71.3%** | 30.0% | 50× |
| 5,000 | 73.1% | **75.5%** | 45.6% | 10× |

## Compiling the Paper

Requires LaTeX with ICML 2025 style files:

```bash
pdflatex main.tex
pdflatex main.tex  # Run twice for references
```

Or copy style files from `../ICML2025_Template/`:
```bash
cp ../ICML2025_Template/*.sty .
cp ../ICML2025_Template/*.bst .
pdflatex main.tex
```

## Citation

```bibtex
@article{nadgir2025entropy,
  title={Entropy-Based Data Pruning for Efficient Vector Search: 
         When Class Centers Beat Decision Boundaries},
  author={Nadgir, Chinmay and Sripada, Pradyumna},
  journal={arXiv preprint},
  year={2025}
}
```

## Practical Applications

- **Vector Database Optimization**: Prioritize low-entropy vectors when memory is limited
- **RAG Systems**: Store canonical documents over edge cases for better retrieval
- **Edge Deployment**: Reduce index size for mobile/serverless vector search
- **Tiered Storage**: Keep low-entropy in hot storage, high-entropy in cold storage

## License

MIT License
