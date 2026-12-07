# ADEGuard: Adverse Event Extraction and Severity Mapping from VAERS Reports

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-adeguard--biobert--ner-yellow)](https://huggingface.co/karthikeyan37/adeguard-biobert-ner)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Demo-ADEGuard-blue)](https://huggingface.co/spaces/karthikeyan37/ADEGuard)

ADEGuard reads free-text adverse event reports and turns them into structured safety signals. A fine-tuned BioBERT model extracts the reaction and the vaccine or drug from each narrative, rule-based cues add severity, similar reactions are grouped by severity and age, and SHAP shows which words drove each prediction.

- **Model:** [karthikeyan37/adeguard-biobert-ner](https://huggingface.co/karthikeyan37/adeguard-biobert-ner) (open weights, PyTorch and ONNX)
- **Live demo:** [huggingface.co/spaces/karthikeyan37/ADEGuard](https://huggingface.co/spaces/karthikeyan37/ADEGuard) (runs in the browser; no installation)
- **Paper (preprint draft, not yet peer reviewed):** [paper/](paper/), LaTeX source with the analysis script and results
- **Author:** Karthikeyan Ravichandran

## Key contributions

1. **Leak-free evaluation protocol for weakly supervised clinical NER.** Hand-labeled reports are de-duplicated and held out as the only test data, any weak-labeled report with the same text is removed from training, and model settings are chosen on a separate validation set.
2. **Diagnosis of a label-convention mismatch.** Weak labels derived from coded VAERS fields (generic vaccine types, single coded terms) differ systematically from how annotators label free text (brand names, longer phrases). A model trained on 672,000 weak-labeled reports alone scored *below* a simple dictionary baseline; this analysis is documented, not hidden.
3. **Two-stage training that resolves it.** Training on weak labels, then briefly on hand labels, raises lenient F1 from 0.552 to 0.758 and strict F1 from 0.070 to 0.364 on held-out reports.
4. **Open, reproducible release.** Model weights, a model card with limitations, the full evaluation script, raw results, and a free in-browser demo, so anyone can verify or reuse the work.

## Recognition

Featured by Codebasics in its results livestream, alongside four other participants, out of 532 participants in Resume Project Challenge #2 for GenAI & Data Science, "ADEGuard: AI for Drug Safety" (results livestream, November 2025).

- Challenge page (shows 532 participants): https://codebasics.io/challenges/all
- LinkedIn post: https://www.linkedin.com/feed/update/urn:li:activity:7395631483257802752/
- Winner announcement video (featured from 9:30): https://www.youtube.com/watch?v=13xBP5X1RGk&t=570s
- Codebasics Certificate of Appreciation, November 15, 2025 (ID CB-CH-2-22-23548)

The original prototype was built for this challenge. The leak-free evaluation, two-stage training, open model release and browser demo were developed independently afterwards.

## The problem

Adverse event reports are written in everyday language ("arm so sore I couldn't lift it, fever 101 the next morning"). Safety teams need those narratives turned into consistent fields: what happened, after which product, and how severe it was. Manual review does not scale to tens of thousands of reports.

## How it works

1. **Data.** Public reports from the U.S. Vaccine Adverse Event Reporting System (VAERS, https://vaers.hhs.gov/data/datasets.html). VAERS covers vaccines, so most "DRUG" entities in this project are vaccines.
2. **Labels.** A small hand-annotated set (`gold_parsed.csv`, 89 reports) plus about 672,000 weakly labeled reports built from VAERS coded symptom fields (`SYMPTOM1` to `SYMPTOM5`) and vaccine fields.
3. **Model.** `dmis-lab/biobert-base-cased-v1.1` fine-tuned for token classification with BIO tags, in two stages (weak labels, then hand labels). Entity types: `ADE` and `DRUG`, plus an experimental `SEVERITY` type.
4. **Severity mapping.** Rule-based cues (for example "mild", "severe", "hospitalized", and fever temperature) plus a sentence-embedding fallback (`all-MiniLM-L6-v2`) describe the severity *wording* in a report as low, medium or high. This is not a clinical assessment.
5. **Grouping.** Sentence embeddings of extracted reactions, combined with severity and age features, are clustered with HDBSCAN or agglomerative clustering.
6. **Explainability.** SHAP token-level contributions for each predicted entity.
7. **Dashboard.** Streamlit app (`app.py`) with tabs for entities, clusters, explanations and how often each reaction and product are reported together in the dataset.

## Evaluation

Results on **26 held-out hand-labeled reports (89 ADE and DRUG entities)**. *Strict* requires exact span boundaries (seqeval); *lenient* counts an overlapping span of the same type.

| System | Strict F1 | Lenient F1 |
|---|---|---|
| Dictionary baseline | 0.259 | 0.443 |
| BioBERT, weak labels only | 0.070 | 0.552 |
| **BioBERT, two-stage (published model)** | **0.364** | **0.758** |

| Published model, by type | Strict F1 | Lenient F1 | Test entities |
|---|---|---|---|
| ADE | 0.313 | 0.753 | 62 |
| DRUG | 0.484 | 0.794 | 27 |

The model finds about three in four reactions and products, but often draws span boundaries differently from the annotators. With 26 test reports these scores are preliminary. Full method, a disclosure of how the test set was used during development, and limitations: [MODEL_CARD.md](MODEL_CARD.md). Raw numbers: [results/results.json](results/results.json).

Reproduce (about 75 minutes on one GPU):

```bash
python evaluate_ner.py --two-stage --clean-gold --epochs 1 --batch-size 32 --bf16 \
  --stage1-dir ./adeguard_stage1 --model ./adeguard_ner_final --stage2-epochs 5,10,20
```

Earlier informal numbers from the original prototype are not reported, because that run's validation data overlapped with its training data.

## Quick start

Try it without installing anything: [live demo](https://huggingface.co/spaces/karthikeyan37/ADEGuard).

Use the model in Python:

```python
from transformers import pipeline

ner = pipeline("token-classification", model="karthikeyan37/adeguard-biobert-ner",
               aggregation_strategy="simple")
ner("Patient received 2nd dose of Shingrix and developed swelling at injection site.")
```

Run the full dashboard:

```bash
git clone https://github.com/Karthikeyan37/ADEGuard_APP.git
cd ADEGuard_APP
pip install -r requirements.txt
# Evaluated model from Hugging Face, into the folder app.py expects
hf download karthikeyan37/adeguard-biobert-ner --local-dir ./biobert_ade_ner_large --exclude "onnx/*"
# Dataset (weak_labeled_dataset.csv, about 900 MB):
#   https://drive.google.com/file/d/1z0MwP1yIeLR6D-RKc1uj22Rmgt-9d7rE/view?usp=sharing
streamlit run app.py
```

## Screenshots

**Dashboard** (Streamlit, `app.py`):

<img width="1500" alt="ADEGuard dashboard showing detected adverse events and vaccines with confidence scores" src="docs/dashboard.png" />

**In-browser demo** ([live](https://huggingface.co/spaces/karthikeyan37/ADEGuard)):

<img width="1100" alt="ADEGuard browser demo highlighting adverse events and vaccines in three short reports" src="docs/browser_demo.png" />

## Responsible use and limitations

- **Research and pharmacovigilance support only.** ADEGuard does not diagnose, give medical advice, or establish that a product caused a reaction. "Reported together in VAERS" means only that at least one report lists both.
- **Data.** VAERS reports are self-reported and unverified; reporting patterns are not incidence rates and may reflect reporting behavior.
- **Small hand-labeled set.** 89 reports in total and 26 for testing, so scores carry wide uncertainty. `SEVERITY` has too few examples to evaluate reliably and is experimental.
- **Coverage.** Zoster vaccines (Shingrix, Zostavax) are the most common products in the hand-labeled reports (42% of DRUG spans), and none mentions a COVID-19 vaccine; accuracy is lower for less-represented products and phrasings, such as COVID-19 vaccines. Performance may also drop on clinical notes, non-English text or rare reactions.
- **Scope.** The app shows how often reactions and products appear together in the data. It does not detect drug–drug interactions.

## Acknowledgments

- Challenge design and dataset guidance: Codebasics Resume Project Challenge #2.
- Data: U.S. Vaccine Adverse Event Reporting System (VAERS), CDC and FDA.
- Base model: BioBERT (DMIS Lab, Korea University).

## How to cite

If you use ADEGuard or its model, please cite:

```bibtex
@software{ravichandran_adeguard_2026,
  author  = {Ravichandran, Karthikeyan},
  title   = {{ADEGuard}: Adverse Event Extraction and Severity Mapping from {VAERS} Reports},
  year    = {2026},
  url     = {https://github.com/Karthikeyan37/ADEGuard_APP},
  note    = {Model: https://huggingface.co/karthikeyan37/adeguard-biobert-ner}
}
```

GitHub's "Cite this repository" button uses [CITATION.cff](CITATION.cff).

## License

MIT, copyright 2025 Karthikeyan Ravichandran.
