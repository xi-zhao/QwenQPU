# QwenQPU: A Large Language Model with an Internal Quantum Processing Unit

[Read the preprint](../QwenQPU.pdf) · [LaTeX source](main.tex) · [Bibliography](references.bib) · [Figures](figures/)

Xi Zhao, Jianhong Lv, Xuejun Zhang, Qisen Wu, Xiangxu Mu, Jingbo Wang, Ximo Wang, Yunlong Yu

## Build the preprint

Use a recent TeX Live installation with pdfLaTeX, BibTeX and latexmk. From the repository root, run

```sh
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The output is `paper/main.pdf`. The [PDF at the repository root](../QwenQPU.pdf) is the published preprint dated December 24, 2026. The source fixes that date so it stays the same on later builds.

For Overleaf, upload the contents of this directory, keeping the `figures/` subdirectory intact. Set `main.tex` as the main document and select pdfLaTeX.

The directory includes the ten vector figures, BibTeX entries and style files from the [ICML 2027 LaTeX distribution](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip). A minimal TeX installation may need additional packages, including `eso-pic` and `forloop`. No model weights or GPU are required to compile the paper.
