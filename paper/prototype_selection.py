"""
Entropy-Based Data Pruning for Efficient Vector Search
=======================================================

This module provides utilities for prototype selection using local label entropy.

Authors: Chinmay Nadgir, Pradyumna Sripada
Affiliation: UCSD Halıcıoğlu Data Science Institute
"""

import numpy as np
from scipy.stats import entropy as scipy_entropy
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.datasets import fetch_openml
from typing import Tuple, Optional, List, Dict
import warnings

warnings.filterwarnings('ignore')


def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load MNIST dataset (raw pixels).
    
    Returns:
        X_train: Training features (60000, 784)
        y_train: Training labels (60000,)
        X_test: Test features (10000, 784)
        y_test: Test labels (10000,)
    """
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    X, y = mnist.data / 255.0, mnist.target.astype(int)
    
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    
    return X_train, y_train, X_test, y_test


def compute_entropy_scores(X: np.ndarray, y: np.ndarray, k: int = 10) -> np.ndarray:
    """
    Compute local label entropy for each point.
    
    For each point, finds k nearest neighbors and computes Shannon entropy
    of the class distribution in that neighborhood.
    
    Args:
        X: Feature matrix (N, D)
        y: Labels (N,)
        k: Number of neighbors for entropy computation
    
    Returns:
        entropies: Entropy score for each point (N,)
    """
    n_samples = len(X)
    n_classes = len(np.unique(y))
    
    # Fit k-NN model
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='auto', n_jobs=-1)
    nn.fit(X)
    
    # Find neighbors (excluding self)
    _, indices = nn.kneighbors(X)
    neighbor_indices = indices[:, 1:]  # Remove self
    
    # Compute entropy for each point
    entropies = np.zeros(n_samples)
    
    for i in range(n_samples):
        neighbor_labels = y[neighbor_indices[i]]
        counts = np.bincount(neighbor_labels, minlength=n_classes)
        probs = counts / k
        
        # Shannon entropy (handle zeros)
        probs_nonzero = probs[probs > 0]
        if len(probs_nonzero) > 0:
            entropies[i] = -np.sum(probs_nonzero * np.log2(probs_nonzero))
        else:
            entropies[i] = 0
    
    return entropies


def select_prototypes(
    X: np.ndarray,
    y: np.ndarray,
    entropies: np.ndarray,
    M: int,
    strategy: str = 'low_entropy'
) -> np.ndarray:
    """
    Select M prototypes using various strategies.
    
    Strategies:
        - 'random': Uniform random selection
        - 'low_entropy': Select lowest entropy points (class centers), balanced
        - 'high_entropy': Select highest entropy points (boundary points)
        - 'hybrid': Mix of low (70%) and high (30%) entropy per class
    
    Args:
        X: Feature matrix (N, D)
        y: Labels (N,)
        entropies: Entropy scores (N,)
        M: Number of prototypes to select
        strategy: Selection strategy
    
    Returns:
        indices: Indices of selected prototypes (M,)
    """
    n_classes = len(np.unique(y))
    
    if strategy == 'random':
        return np.random.permutation(len(X))[:M]
    
    elif strategy == 'low_entropy':
        # Class-balanced low entropy selection
        selected = []
        per_class = M // n_classes
        
        for c in range(n_classes):
            class_idx = np.where(y == c)[0]
            class_ent = entropies[class_idx]
            order = np.argsort(class_ent)  # Ascending (low first)
            selected.extend(class_idx[order[:per_class]])
        
        # Fill remaining slots
        remaining = M - len(selected)
        if remaining > 0:
            unused = list(set(range(len(X))) - set(selected))
            unused_ent = entropies[unused]
            extra = np.array(unused)[np.argsort(unused_ent)[:remaining]]
            selected.extend(extra)
        
        return np.array(selected)
    
    elif strategy == 'high_entropy':
        # Global high entropy selection
        return np.argsort(-entropies)[:M]
    
    elif strategy == 'hybrid':
        # 70% low entropy, 30% high entropy per class
        selected = []
        per_class = M // n_classes
        n_low = int(per_class * 0.7)
        n_high = per_class - n_low
        
        for c in range(n_classes):
            class_idx = np.where(y == c)[0]
            class_ent = entropies[class_idx]
            order = np.argsort(class_ent)
            
            selected.extend(class_idx[order[:n_low]])      # Low entropy
            selected.extend(class_idx[order[-n_high:]])   # High entropy
        
        return np.array(selected)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def evaluate_prototypes(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    indices: np.ndarray
) -> float:
    """
    Evaluate 1-NN accuracy using selected prototypes.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        indices: Indices of selected prototypes
    
    Returns:
        accuracy: Classification accuracy on test set
    """
    clf = KNeighborsClassifier(n_neighbors=1, algorithm='auto', n_jobs=-1)
    clf.fit(X_train[indices], y_train[indices])
    return clf.score(X_test, y_test)


def run_experiments(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    M_values: List[int],
    strategies: List[str],
    k: int = 10,
    n_trials: int = 5,
    verbose: bool = True
) -> Dict:
    """
    Run full experimental suite.
    
    Args:
        X_train, y_train, X_test, y_test: Data splits
        M_values: List of prototype counts to test
        strategies: List of selection strategies
        k: Neighbors for entropy computation
        n_trials: Number of random trials
        verbose: Print progress
    
    Returns:
        results: Dictionary with means and stds for each strategy and M
    """
    if verbose:
        print("Computing entropy scores...")
    entropies = compute_entropy_scores(X_train, y_train, k=k)
    
    results = {s: {'mean': [], 'std': []} for s in strategies}
    
    for M in M_values:
        if verbose:
            print(f"\nM = {M}")
        
        for strategy in strategies:
            accuracies = []
            
            for trial in range(n_trials):
                np.random.seed(trial)
                indices = select_prototypes(X_train, y_train, entropies, M, strategy)
                acc = evaluate_prototypes(X_train, y_train, X_test, y_test, indices)
                accuracies.append(acc)
            
            mean_acc = np.mean(accuracies)
            std_acc = np.std(accuracies, ddof=1)
            
            results[strategy]['mean'].append(mean_acc)
            results[strategy]['std'].append(std_acc)
            
            if verbose:
                print(f"  {strategy:15s}: {mean_acc:.4f} ± {std_acc:.4f}")
    
    return results, entropies


def compute_confidence_interval(std: float, n: int = 5, alpha: float = 0.05) -> float:
    """
    Compute confidence interval half-width using t-distribution.
    
    Args:
        std: Sample standard deviation
        n: Sample size
        alpha: Significance level (0.05 for 95% CI)
    
    Returns:
        ci: Confidence interval half-width
    """
    # t_{alpha/2, n-1} for 95% CI with n=5 is 2.776
    t_critical = {
        (0.05, 4): 2.776,
        (0.05, 9): 2.262,
        (0.05, 19): 2.093,
    }
    t_val = t_critical.get((alpha, n-1), 2.0)  # Default fallback
    return t_val * std / np.sqrt(n)


if __name__ == "__main__":
    # Quick demo
    print("Loading MNIST...")
    X_train, y_train, X_test, y_test = load_mnist()
    
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Run small experiment
    M_values = [1000, 5000]
    strategies = ['random', 'low_entropy', 'high_entropy']
    
    results, entropies = run_experiments(
        X_train, y_train, X_test, y_test,
        M_values, strategies,
        k=10, n_trials=3
    )
    
    print("\nExperiment complete!")
