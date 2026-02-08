# Makefile for arXiv submission
# Run from: /Users/chinmay/Documents/UCSD Study/Winter/CSE 251/arxiv_submission/

.PHONY: all style figures paper clean cleanall arxiv

# Default target
all: style paper

# Copy ICML style files from sibling directory
style:
	@echo "Copying ICML 2025 style files..."
	@cp "../ICML2025_Template/icml2025.sty" . 2>/dev/null || echo "  icml2025.sty not found"
	@cp "../ICML2025_Template/icml2025.bst" . 2>/dev/null || echo "  icml2025.bst not found"
	@cp "../ICML2025_Template/algorithm.sty" . 2>/dev/null || echo "  algorithm.sty not found"
	@cp "../ICML2025_Template/algorithmic.sty" . 2>/dev/null || echo "  algorithmic.sty not found"
	@cp "../ICML2025_Template/fancyhdr.sty" . 2>/dev/null || echo "  fancyhdr.sty not found"
	@echo "Done."

# Generate figures (requires running Jupyter notebook)
figures:
	@echo "Run the notebook to generate figures:"
	@echo "  jupyter notebook prototype_selection_modern.ipynb"
	@echo "Figures will be saved as fig*.pdf and fig*.png"

# Compile paper (runs pdflatex twice for references)
paper: style
	@echo "Compiling LaTeX..."
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex
	@echo "Done. Output: main.pdf"

# Clean auxiliary files
clean:
	rm -f *.aux *.log *.out *.bbl *.blg *.nav *.snm *.toc *.vrb

# Clean all generated files
cleanall: clean
	rm -f main.pdf *.pyc experiment_results.json
	rm -rf __pycache__ data/

# Create arXiv tarball
arxiv: paper
	@echo "Creating arXiv submission tarball..."
	tar -cvzf arxiv_submission.tar.gz \
		main.tex main.pdf \
		icml2025.sty icml2025.bst algorithm.sty algorithmic.sty fancyhdr.sty \
		fig*.pdf fig*.png \
		README.md prototype_selection.py
	@echo "Created: arxiv_submission.tar.gz"
