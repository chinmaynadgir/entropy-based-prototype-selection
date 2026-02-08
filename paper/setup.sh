#!/bin/bash
# Setup script for arXiv submission

echo "Setting up arXiv submission folder..."

# Copy ICML style files
echo "Copying ICML 2025 style files..."
cp ../ICML2025_Template/icml2025.sty . 2>/dev/null || echo "icml2025.sty not found"
cp ../ICML2025_Template/icml2025.bst . 2>/dev/null || echo "icml2025.bst not found"
cp ../ICML2025_Template/algorithm.sty . 2>/dev/null || echo "algorithm.sty not found"
cp ../ICML2025_Template/algorithmic.sty . 2>/dev/null || echo "algorithmic.sty not found"
cp ../ICML2025_Template/fancyhdr.sty . 2>/dev/null || echo "fancyhdr.sty not found"

echo "Done! Style files copied."

# Check for Python dependencies
echo ""
echo "Checking Python dependencies..."
python3 -c "import numpy, scipy, sklearn, matplotlib, torch, torchvision" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "All Python dependencies found!"
else
    echo "Some dependencies missing. Install with:"
    echo "  pip install numpy scipy scikit-learn matplotlib torch torchvision seaborn"
fi

# Optional (TrustNLP text experiment)
python3 -c "import datasets, sentence_transformers" 2>/dev/null
if [ $? -eq 0 ]; then
    echo "Optional TrustNLP dependencies found (datasets, sentence-transformers)."
else
    echo "Optional TrustNLP dependencies missing. Install with:"
    echo "  pip install datasets sentence-transformers"
fi

echo ""
echo "Next steps:"
echo "  1. Run the Jupyter notebook to generate figures:"
echo "     jupyter notebook prototype_selection_modern.ipynb"
echo ""
echo "  2. Compile the LaTeX paper:"
echo "     pdflatex main.tex"
echo "     pdflatex main.tex"
echo ""
echo "  3. Create arXiv tarball:"
echo "     make arxiv"
