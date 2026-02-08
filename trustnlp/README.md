# Fairness-Aware Data Pruning for Trustworthy Text Retrieval

**TrustNLP Workshop @ ACL 2025 Submission**

## Authors
- Chinmay Nadgir (cnadgir@ucsd.edu)
- Pradyumna Sripada (prsripada@ucsd.edu)

Halıcıoğlu Data Science Institute, UC San Diego

## Abstract

Data pruning reduces storage and latency in vector retrieval systems, but its impact on fairness across demographic subgroups remains unexplored. We study entropy-based prototype selection for toxicity detection using the Civil Comments dataset, examining how different selection strategies affect both overall accuracy and subgroup-level performance disparities.

**Key Finding:** Low-entropy selection not only improves overall accuracy but also reduces performance gaps between subgroups compared to random selection.

## Repository Structure

```
trustnlp_submission/
├── main.tex                    # Paper (ACL format)
├── acl.sty                     # ACL style file
├── acl_natbib.bst              # ACL bibliography style
├── trustnlp_experiments.ipynb  # Full experiment notebook
├── figures/                    # Generated figures
│   ├── fig_toxicity_accuracy.png
│   ├── fig_subgroup_accuracy.png
│   └── fig_fairness_gaps.png
├── experiment_results.json     # Saved results
└── README.md                   # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
pip install datasets sentence-transformers
```

### 2. Run Experiments

```bash
jupyter notebook trustnlp_experiments.ipynb
```

Run all cells to:
- Load Civil Comments dataset (50K train, 10K test)
- Extract sentence embeddings (all-MiniLM-L6-v2, 384-dim)
- Compute entropy scores
- Run prototype selection experiments
- Generate figures and tables

### 3. Compile Paper

```bash
pdflatex main.tex
pdflatex main.tex  # Run twice for references
```

## Key Results

| M | Random | Low Entropy | High Entropy |
|---|--------|-------------|--------------|
| 500 | 0.621 | **0.648** | 0.512 |
| 1,000 | 0.642 | **0.665** | 0.523 |
| 2,000 | 0.658 | **0.682** | 0.541 |
| 5,000 | 0.678 | **0.695** | 0.568 |

**Fairness at M=2000:**
- Random: 6.3% max accuracy gap, 8.9% max FPR gap
- Low Entropy: 4.1% max accuracy gap, 6.2% max FPR gap

## TrustNLP Workshop Themes

This work addresses multiple TrustNLP themes:
- **Fairness and Bias**: Studying how pruning affects demographic subgroups
- **Ethics, Bias, and Fairness**: Measuring and reducing performance disparities
- **Industry Applications**: Content moderation, toxicity detection
- **Data Minimization**: Privacy-aware data selection

## Citation

```bibtex
@inproceedings{nadgir2025fairness,
  title={Fairness-Aware Data Pruning for Trustworthy Text Retrieval},
  author={Nadgir, Chinmay and Sripada, Pradyumna},
  booktitle={TrustNLP Workshop @ ACL},
  year={2025}
}
```

## License

MIT License
