all: main.pdf

main.pdf: main.tex refs.bib $(wildcard ../figures/generated/*.pdf) $(wildcard ../figures/drawio/*.pdf)
	latexmk -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex
