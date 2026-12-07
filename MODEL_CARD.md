---
language: en
license: mit
base_model: dmis-lab/biobert-base-cased-v1.1
pipeline_tag: token-classification
library_name: transformers
tags:
- token-classification
- ner
- biomedical
- pharmacovigilance
- adverse-drug-events
- vaers
- weak-supervision
---

# ADEGuard BioBERT NER

A BioBERT model that extracts **adverse events (`ADE`)** and **vaccines or drugs (`DRUG`)** from free-text adverse event reports, using BIO tags. A third type, `SEVERITY`, is included but is experimental (see Limitations).

It was trained on public reports from the U.S. Vaccine Adverse Event Reporting System (VAERS), using weak labels for about 672,000 reports followed by a short fine-tune on hand-labeled reports.

- **Code and full pipeline:** https://github.com/Karthikeyan37/ADEGuard_APP
- **Live demo (runs in your browser):** https://huggingface.co/spaces/karthikeyan37/ADEGuard

## Quick start

```python
from transformers import pipeline

ner = pipeline("token-classification",
               model="karthikeyan37/adeguard-biobert-ner",
               aggregation_strategy="simple")

ner("Patient received 2nd dose of Shingrix and developed severe headache, "
    "fever of 101 and swelling at injection site.")
# DRUG: "2nd dose of Shingrix"
# ADE:  "severe headache, fever of 101 and"
# ADE:  "swelling at injection site"
```

## Results

Evaluated on **26 held-out hand-labeled reports (89 ADE and DRUG entities)** that were never used for training or model selection. No test report, or any weak-labeled report with the same text, was seen in training.

- **Strict:** an entity counts only if its type and exact boundaries match (seqeval).
- **Lenient:** an entity counts if it overlaps a hand-labeled entity of the same type.

| System | Strict F1 | Lenient F1 |
|---|---|---|
| Dictionary baseline (exact match against hand-labeled training entities) | 0.259 | 0.443 |
| BioBERT, weak labels only | 0.070 | 0.552 |
| **BioBERT, two-stage (this model)** | **0.364** | **0.758** |

Per entity type, this model:

| Type | Strict P / R / F1 | Lenient P / R / F1 | Test entities |
|---|---|---|---|
| ADE | 0.292 / 0.339 / 0.313 | 0.764 / 0.742 / 0.753 | 62 |
| DRUG | 0.429 / 0.556 / 0.484 | 0.743 / 0.852 / 0.794 | 27 |

**How to read this.** The model finds roughly three out of four reactions and drugs (lenient), but often draws span boundaries differently from the annotators (strict). For example, it may tag `severe headache, fever of 101` as one span where an annotator tagged two. With only 26 test reports, these scores carry wide uncertainty and should be treated as preliminary.

Full numbers, including the micro averages: [`results/results.json`](results/results.json).

### Browser (ONNX) versions

`onnx/model.onnx` is an exact export (same predictions as the PyTorch weights). `onnx/model_quantized.onnx` is an 8-bit version, 4x smaller, used by default in the live demo. On the same test set:

| Version | Size | Strict F1 | Lenient F1 |
|---|---|---|---|
| PyTorch / `onnx/model.onnx` | 431 MB | 0.364 | 0.758 |
| `onnx/model_quantized.onnx` (8-bit) | 108 MB | 0.342 | 0.755 |

```js
import { pipeline } from "@huggingface/transformers";
const ner = await pipeline("token-classification", "karthikeyan37/adeguard-biobert-ner", { dtype: "q8" });
// Returns one label per word-piece. To group them into whole entities, see ner.js in the demo Space.
```

## Training method

1. **Weak labels (stage 1).** About 672,000 VAERS reports, labeled automatically by matching coded symptom terms (`SYMPTOM1`–`SYMPTOM5`) and vaccine-type fields back to the free text. 1 epoch, batch size 32, learning rate 2e-5, bf16.
2. **Hand labels (stage 2).** The stage-1 model was fine-tuned on 63 hand-labeled reports (learning rate 3e-5, batch size 8). The number of epochs (5, 10 or 20) was chosen on 12 validation reports; 20 was selected, then retrained on the 51 training + 12 validation reports.

**Why two stages.** The weak labels and the hand labels follow different conventions: weak `DRUG` labels are generic vaccine types (`zoster`, `influenza`), while annotators tagged brand names and phrases (`Shingrix`, `1st dose of shingrix`); weak `ADE` labels are single coded terms (`headache`), while annotators tagged longer phrases (`fever of 100.5`). A model trained on weak labels alone scored below the dictionary baseline. Stage 2 teaches the model the hand-labeling conventions.

**Hand-label clean-up.** Before training and evaluation, a fixed mechanical rule was applied to the hand labels: trim surrounding whitespace, quotes and sentence punctuation; drop spans with fewer than two letters or digits; drop exact duplicates; where spans overlap, keep the longest. This reduced 446 spans to 337. The rule is in `clean_spans()` in `evaluate_ner.py`.

### Evaluation protocol and disclosure

- The test reports were fixed by a seeded random split before any of these experiments.
- Model selection used only the validation reports.
- In the interest of full transparency: an earlier weak-only model was scored on this test set, and its poor result is what led to the two-stage design. During development, a pipeline smoke test on a 3,000-report subset also printed test scores; no setting was changed after it. The final configuration was evaluated on the test set once.

### Reproduce

```bash
python evaluate_ner.py --two-stage --clean-gold --epochs 1 --batch-size 32 --bf16 \
  --stage1-dir ./adeguard_stage1 --model ./adeguard_ner_final --stage2-epochs 5,10,20
```

Requires `gold_parsed.csv` and `weak_labeled_dataset.csv` (links in the GitHub README), and `transformers` 4.x (tested with 4.57.6). Trained on one NVIDIA GB10 GPU in about 75 minutes.

## Intended use

Research and pharmacovigilance support: helping people review and organize large volumes of free-text adverse event reports.

**Not for** diagnosis, clinical decisions, or establishing that a product caused a reaction.

## Limitations

- **Small hand-labeled set.** 89 reports in total; 26 for testing. Scores could shift noticeably on a larger test set.
- **`SEVERITY` is experimental.** Only 10 hand-labeled examples in total (2 in the test set) and no weak labels; it should not be relied on.
- **Vaccine coverage.** Zoster vaccines (Shingrix, Zostavax) are the most common products in the hand-labeled reports (42% of DRUG spans), and none of the 89 reports mentions a COVID-19 vaccine. Phrasings for less-represented products, such as COVID-19 vaccines, are handled less reliably; for example, `Pfizer COVID-19 vaccine` may be split into fragments.
- **Noisy labels.** Weak labels come from coded fields and miss many mentions; hand labels have inconsistent span boundaries.
- **Data source.** VAERS reports are self-reported and unverified, and reporting patterns are not incidence rates. Performance may drop on clinical notes, non-English text or rare reactions.

## Author

Karthikeyan Ravichandran. The original prototype was built for the Codebasics Resume Project Challenge #2 ("ADEGuard: AI for Drug Safety"), where it was featured among five participants out of 532. The leak-free evaluation, two-stage training, open model release and browser demo were developed independently afterwards.

Base model: [BioBERT](https://huggingface.co/dmis-lab/biobert-base-cased-v1.1) (DMIS Lab, Korea University). Data: VAERS (CDC and FDA).

## Citation

```bibtex
@software{ravichandran_adeguard_2026,
  author  = {Ravichandran, Karthikeyan},
  title   = {{ADEGuard}: Adverse Event Extraction and Severity Mapping from {VAERS} Reports},
  year    = {2026},
  url     = {https://github.com/Karthikeyan37/ADEGuard_APP},
  note    = {Model: https://huggingface.co/karthikeyan37/adeguard-biobert-ner}
}
```
