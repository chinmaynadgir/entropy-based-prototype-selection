# Makefile for TrustNLP Submission

.PHONY: all paper clean figures

all: paper

# Compile paper
paper: main.tex
	pdflatex main.tex
	pdflatex main.tex
	@echo "Paper compiled: main.pdf"

# Clean auxiliary files
clean:
	rm -f *.aux *.log *.out *.bbl *.blg *.toc *.lof *.lot
	@echo "Cleaned auxiliary files"

# Clean everything including PDF
cleanall: clean
	rm -f main.pdf
	@echo "Cleaned all generated files"

# Run experiments (requires Jupyter)
experiments:
	jupyter nbconvert --to notebook --execute trustnlp_experiments.ipynb
	@echo "Experiments complete"

# Create submission tarball
submission: paper
	tar -czvf trustnlp_submission.tar.gz \
		main.tex main.pdf \
		acl.sty acl_natbib.bst \
		figures/*.png figures/*.pdf \
		README.md
	@echo "Created: trustnlp_submission.tar.gz"
