# ADEGuard: Adverse Event Extraction and Severity Mapping from VAERS Reports

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

ADEGuard reads free-text adverse event reports and turns them into structured safety signals. A fine-tuned BioBERT model extracts the reaction, the vaccine or drug, and severity cues from each narrative; similar reactions are grouped by severity and age; and SHAP shows which words drove each prediction.

Built by Karthikeyan Ravichandran as a solution to the **Codebasics Resume Project Challenge #2 for GenAI & Data Science ("ADEGuard: AI for Drug Safety")**.

## Recognition

Featured by Codebasics in its results livestream, alongside four other participants, out of 532 participants in Resume Project Challenge #2 for GenAI & Data Science, "ADEGuard: AI for Drug Safety" (results livestream, November 2025).

- Challenge page (shows 532 participants): https://codebasics.io/challenges/all

- LinkedIn post: https://www.linkedin.com/feed/update/urn:li:activity:7395631483257802752/
- Winner announcement video (featured from 9:30): https://www.youtube.com/watch?v=13xBP5X1RGk&t=570s
- Codebasics Certificate of Appreciation, November 15, 2025 (ID CB-CH-2-22-23548)

## The problem

Adverse event reports are written in everyday language ("arm so sore I couldn't lift it, fever 101 the next morning"). Safety teams need those narratives turned into consistent fields: what happened, after which product, and how severe it was. Manual review does not scale to tens of thousands of reports.

## How it works

1. **Data.** Public reports from the U.S. Vaccine Adverse Event Reporting System (VAERS, https://vaers.hhs.gov/data/datasets.html). Note that VAERS covers vaccines, so most "DRUG" entities in this project are vaccines.
2. **Labels.** A small hand-annotated set (`gold_parsed.csv`) plus a larger weakly labeled set built from VAERS coded symptom fields (`SYMPTOM1` to `SYMPTOM5`) and vaccine fields.
3. **Model.** `dmis-lab/biobert-base-cased-v1.1` fine-tuned for token classification with BIO tags for three entity types: `ADE`, `DRUG`, `SEVERITY`.
4. **Severity mapping.** Rule-based cues (for example "mild", "severe", "hospitalized", and fever temperature) plus a sentence-embedding fallback (`all-MiniLM-L6-v2`) assign low, medium or high severity.
5. **Grouping.** Sentence embeddings of extracted reactions, combined with severity and age features, are clustered with HDBSCAN or agglomerative clustering.
6. **Explainability.** SHAP token-level contributions for each predicted entity.
7. **Dashboard.** Streamlit app (`app.py`) with tabs for entities, clusters, explanations and reaction–product co-occurrence in the dataset.

## Evaluation

Run `evaluate_ner.py`. It removes duplicate reports, holds out hand-labeled reports only as the test set, makes sure no test report appears in training, and reports entity-level precision, recall and F1 for the model and for a simple dictionary baseline.

Results will be published here only after a full run of this script on the de-duplicated, leak-free test set. Earlier informal numbers from the original training run are not reported, because that run's validation data overlapped with training data.

## Quick start

```bash
git clone https://github.com/Karthikeyan37/ADEGuard_APP.git
cd ADEGuard_APP
pip install -r requirements.txt
# Download the fine-tuned weights into ./biobert_ade_ner_large
# Weights: https://drive.google.com/drive/folders/1BA2rh6-vqJxVFfnT-ek1iXGIUYF2VDhR?usp=drive_link
# Dataset: https://drive.google.com/file/d/1z0MwP1yIeLR6D-RKc1uj22Rmgt-9d7rE/view?usp=sharing
streamlit run app.py
```

## Screenshots

<img width="1897" height="959" alt="ADEGuard dashboard" src="https://github.com/user-attachments/assets/0958f51f-6384-4031-894b-2ce4151ac36f" />

<img width="769" height="327" alt="Entity extraction example" src="https://github.com/user-attachments/assets/bf7e7c9b-2a75-47ed-a92c-a3da1ea2bacc" />

## Limitations

- Research and monitoring tool only. It does not diagnose, and it does not establish that a product caused a reaction.
- The hand-labeled set is small, and weak labels from coded fields are noisy.
- VAERS reports are self-reported and include unverified events; patterns may reflect reporting behavior.
- Performance may drop on clinical notes, non-English text or rare reactions.
- The app shows how often reactions and products appear together in the data. It does not detect drug–drug interactions.

## Acknowledgments

- Challenge design and dataset guidance: Codebasics Resume Project Challenge #2.
- Data: U.S. Vaccine Adverse Event Reporting System (VAERS), CDC and FDA.
- Base model: BioBERT (DMIS Lab, Korea University).

## How to cite

Ravichandran, K. (2025). ADEGuard: Adverse Event Extraction and Severity Mapping from VAERS Reports [Computer software]. https://github.com/Karthikeyan37/ADEGuard_APP

## License

MIT, copyright 2025 Karthikeyan Ravichandran.
