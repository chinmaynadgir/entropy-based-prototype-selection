# Entropy-Based Data Pruning for Efficient Vector Search

**Paper**: *Entropy-Based Data Pruning for Efficient Vector Search: When Class Centers Beat Decision Boundaries*

Research on prototype selection for vector databases, demonstrating that low-entropy data points (class centers) consistently outperform high-entropy points (decision boundaries) for nearest-neighbor retrieval under memory constraints.

## Key Findings

- **60x compression** with minimal accuracy loss: 1,000 prototypes from 60,000 training samples
- **Low-entropy selection achieves 89.2% accuracy** vs. 30.8% for high-entropy on MNIST at 1,000 prototypes
- Results hold across datasets (MNIST, CIFAR-10) and representations (raw pixels, ResNet, CLIP embeddings)
- Contradicts active learning heuristics where boundary points are typically prioritized

## Method

For each training point, we compute the Shannon entropy of labels among its k nearest neighbors:

```
H(x_i) = -Σ p_c(x_i) · log₂(p_c(x_i))
```

- **Low entropy (≈ 0)**: Neighbors share the same label → class center
- **High entropy (≈ log₂ C)**: Neighbors from multiple classes → decision boundary

### Selection Strategies
1. **Random** (baseline)
2. **Low-entropy** — selects class centers
3. **High-entropy** — selects boundary points
4. **Hybrid** — 50% centers + 50% boundaries with class balance

## Results

| Strategy | MNIST (1K prototypes) | CIFAR-10 (Raw) |
|----------|----------------------|-----------------|
| Low-entropy | **89.2%** | Best performer |
| Random | 88.0% | Baseline |
| High-entropy | 30.8% | Worst performer |
| Hybrid | Competitive | Competitive |

## Tech Stack

- **Core**: NumPy, scikit-learn, SciPy
- **Deep Learning**: PyTorch, torchvision (ResNet18, ResNet50, CLIP embeddings)
- **Visualization**: matplotlib, seaborn
- **Paper**: LaTeX (ICML 2025 format)

## Project Structure

```
├── prototype_selection.py                # Core algorithm implementation
├── experiments/
│   └── prototype_selection.ipynb         # Exploratory experiments
├── paper/
│   ├── main.tex                          # ICML 2025 submission
│   ├── main.pdf                          # Compiled paper
│   ├── prototype_selection.py            # Reproducible experiment code
│   ├── prototype_selection_modern.ipynb   # Modern embeddings experiments
│   ├── setup.sh                          # Environment setup
│   └── fig*.png                          # Result figures
├── trustnlp/
│   ├── main.tex                          # TrustNLP submission
│   ├── trustnlp_experiments.ipynb        # Fairness & toxicity experiments
│   └── figures/                          # TrustNLP result figures
└── README.md
```

## Getting Started

```bash
pip install numpy scikit-learn scipy matplotlib seaborn torch torchvision
python prototype_selection.py
```

## Citation

```bibtex
@article{nadgir2025entropy,
  title={Entropy-Based Data Pruning for Efficient Vector Search: When Class Centers Beat Decision Boundaries},
  author={Nadgir, Chinmay and Sripada, Pradyumna},
  year={2025}
}
```
