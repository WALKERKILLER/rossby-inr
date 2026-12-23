all: main.pdf

main.pdf: main.tex $(wildcard sections/*.tex) $(wildcard tables/*.tex) ../paper/refs.bib ../paper/generated/numbers.tex $(wildcard ../figures/generated-zh/*.pdf) $(wildcard ../figures/drawio/*-zh.pdf)
	latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex
