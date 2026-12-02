---
language: en
license: mit
base_model: dmis-lab/biobert-base-cased-v1.1
tags: [token-classification, ner, biomedical, pharmacovigilance, vaers]
---

# ADEGuard BioBERT NER

Fine-tuned from `dmis-lab/biobert-base-cased-v1.1` to extract three entity types from free-text adverse event reports: `ADE` (the reaction), `DRUG` (the vaccine or drug) and `SEVERITY` (severity cues), using BIO tags.

## Training data
Public reports from the U.S. Vaccine Adverse Event Reporting System (VAERS). A small hand-labeled set (`gold_parsed.csv`, 89 unique reports after de-duplication) plus weak labels built from VAERS coded symptom and vaccine fields.

## Evaluation
Entity-level precision, recall and F1 (seqeval) on a held-out set of hand-labeled reports with no overlap with training data. See `evaluate_ner.py` in https://github.com/Karthikeyan37/ADEGuard_APP. Results are added here only after a full run of that script.

## Intended use and limits
Research and safety-monitoring support only. It does not diagnose, and it does not establish that a product caused a reaction. VAERS reports are self-reported and unverified. Performance may drop on clinical notes, non-English text or rare reactions.

## Author
Karthikeyan Ravichandran. Built as a solution to the Codebasics Resume Project Challenge #2 for GenAI & Data Science ("ADEGuard: AI for Drug Safety").
