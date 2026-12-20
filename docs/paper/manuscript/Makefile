# Run from docs/paper/manuscript. The OUP class and .bst ship with TeX Live.
SHELL := /bin/bash
TEXBIN ?= /data/texlive/2026/bin/x86_64-linux
export PATH := $(TEXBIN):$(PATH)
export BIBINPUTS := $(CURDIR):
QA_DIR ?= /tmp/nestpose_manuscript_qa
.DEFAULT_GOAL := all
.PHONY: all main.pdf check qa
all: main.pdf

# A new directory on every call prevents a stale PDF, .aux or .bbl from passing.
# Leave diagnostics in the printed /tmp path, including on a failed build.
main.pdf:
	@set -euo pipefail; \
	build=$$(mktemp -d /tmp/nestpose-manuscript.XXXXXXXX); \
	echo "Build directory $$build"; \
	"$(TEXBIN)/latexmk" -norc -pdf -bibtex -interaction=nonstopmode \
	  -halt-on-error -file-line-error -outdir="$$build" \
	  -pdflatex='$(TEXBIN)/pdflatex -no-shell-escape %O %S' \
	  -e '$$bibtex = "$(TEXBIN)/bibtex %O %S";' main.tex \
	  > "$$build/latexmk.txt" 2>&1 || { tail -n 60 "$$build/latexmk.txt"; exit 1; }; \
	if grep -Ei '^!|LaTeX Error|Package .* Error|undefined|multiply defined|Missing character:|Rerun to get|Citation .* missing' "$$build/main.log" \
	  || grep -Ei 'Warning--|error message|I couldn.t open' "$$build/main.blg"; then exit 1; fi; \
	awk '/Overfull \\[hv]box/ {print; if (substr($$3,2)+0 > 10) bad=1} END {exit bad}' "$$build/main.log"; \
	pdftotext -layout "$$build/main.pdf" "$$build/text.txt"; \
	if grep -F '??' "$$build/text.txt"; then exit 1; fi; \
	grep -E 'Output written|NESTPOSE ' "$$build/main.log"; \
	grep 'used .* entr' "$$build/main.blg"; \
	cp "$$build/main.pdf" main.pdf

check: main.pdf
	@pdfinfo main.pdf | grep -E 'Pages:|Page size:'
	@pdfimages -list main.pdf

qa: check
	@mkdir -p "$(QA_DIR)"
	pdftoppm -png -r 150 main.pdf "$(QA_DIR)/page"
	@echo "Inspect every page in $(QA_DIR)"
