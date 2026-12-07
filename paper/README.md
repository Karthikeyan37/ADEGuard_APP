# Paper: preprint draft

**Two-Stage Weak Supervision and Leak-Free Evaluation for Adverse Event and Vaccine Extraction from VAERS Narratives**
Karthikeyan Ravichandran, Independent Researcher

Status: draft prepared for arXiv (cs.CL); not yet peer reviewed.

| File | Contents |
|---|---|
| `main.tex` | Paper source (about 4 pages) |
| `references.bib` | References, checked against their DOI or ACL Anthology records |
| `analysis.py` | Bootstrap confidence intervals, paired bootstrap, error types and data statistics |
| `analysis.json` | Output of `analysis.py`; every number in the paper traces to this file or `../results/results.json` |

Build the PDF with any LaTeX distribution (for example `latexmk -pdf main.tex`) or by uploading `main.tex` and `references.bib` to Overleaf.

Re-run the analysis (needs the trained models from `../evaluate_ner.py --two-stage` in the repository root):

```bash
python paper/analysis.py
```
