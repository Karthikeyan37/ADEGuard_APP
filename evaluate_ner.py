"""
Honest evaluation for ADEGuard.

Steps
1. Load the hand-labeled set (gold_parsed.csv), remove duplicate reports and
   report any reports that appear twice with different labels.
2. Hold out a share of the unique hand-labeled reports as the TEST set.
3. Build a TRAIN set from the remaining gold reports plus the weak-labeled
   reports, dropping any report whose text also appears in the test set.
4. Optionally fine-tune BioBERT on TRAIN only (--train). Otherwise evaluate an
   existing model folder, but only if it was trained without the test reports.
5. Report entity-level precision, recall and F1 (seqeval) per entity type,
   for the model and for a simple dictionary baseline.

Usage
  python evaluate_ner.py --split-only
  python evaluate_ner.py --train --epochs 3
  python evaluate_ner.py --model ./adeguard_eval_model

Requires: pandas, scikit-learn, spacy, transformers, datasets, torch, seqeval
"""
import argparse
import ast
import json
import random
from pathlib import Path

import pandas as pd
import spacy

LABELS = ["O", "B-ADE", "I-ADE", "B-DRUG", "I-DRUG", "B-SEVERITY", "I-SEVERITY"]
L2I = {l: i for i, l in enumerate(LABELS)}
NLP = spacy.blank("en")
OUT = Path("eval_outputs")


def norm(text):
    return " ".join(str(text).split()).strip().lower()


def parse_spans(x):
    if isinstance(x, list):
        return x
    if pd.isna(x):
        return []
    for loader in (json.loads, ast.literal_eval):
        try:
            v = loader(x)
            return v if isinstance(v, list) else []
        except Exception:
            continue
    return []


def to_bio(text, spans):
    doc = NLP(text)
    tags = ["O"] * len(doc)
    for s in spans:
        if not isinstance(s, dict) or s.get("label") not in ("ADE", "DRUG", "SEVERITY"):
            continue
        start, end, lab = s.get("start"), s.get("end"), s["label"]
        if start is None or end is None:
            continue
        first = True
        for i, tok in enumerate(doc):
            ts, te = tok.idx, tok.idx + len(tok)
            if te <= start or ts >= end:
                continue
            tags[i] = ("B-" if first else "I-") + lab
            first = False
    return [t.text for t in doc], tags


def load_gold(path):
    df = pd.read_csv(path)
    df["spans"] = df["labels"].apply(parse_spans)
    df["key"] = df["text"].apply(norm)
    conflicts = (
        df.groupby("key")["labels"].nunique().loc[lambda s: s > 1].index.tolist()
    )
    print(f"Gold rows: {len(df)}, unique reports: {df['key'].nunique()}, "
          f"reports with conflicting labels: {len(conflicts)}")
    df = df.drop_duplicates("key", keep="first").reset_index(drop=True)
    return df, conflicts


def load_weak(path):
    if not Path(path).exists():
        print(f"Weak-labeled file not found ({path}); training on gold only.")
        return pd.DataFrame(columns=["text", "spans", "key"])
    df = pd.read_csv(path, low_memory=False)
    col = "SYMPTOM_TEXT" if "SYMPTOM_TEXT" in df.columns else "text"
    df = df.rename(columns={col: "text"})
    df["spans"] = df["weak_labels"].apply(parse_spans) if "weak_labels" in df.columns else [[]] * len(df)
    df = df[df["text"].notna()]
    df["key"] = df["text"].apply(norm)
    return df[["text", "spans", "key"]]


def make_splits(gold, weak, test_share, seed):
    keys = gold["key"].tolist()
    random.Random(seed).shuffle(keys)
    n_test = max(1, int(len(keys) * test_share))
    test_keys = set(keys[:n_test])
    test = gold[gold["key"].isin(test_keys)]
    train_gold = gold[~gold["key"].isin(test_keys)]
    leaked = weak["key"].isin(test_keys).sum()
    train = pd.concat([train_gold, weak[~weak["key"].isin(test_keys)]], ignore_index=True)
    print(f"Test reports (hand-labeled only): {len(test)}; train reports: {len(train)}; "
          f"weak reports removed because they match a test report: {leaked}")
    return train, test


def records(df):
    out = []
    for text, spans in zip(df["text"], df["spans"]):
        toks, tags = to_bio(str(text), spans)
        if toks:
            out.append({"tokens": toks, "ner_tags": tags})
    return out


def dictionary_baseline(train_recs, test_recs):
    """Tag any test token sequence that exactly matches an entity seen in training."""
    lexicon = {}
    for r in train_recs:
        cur, lab = [], None
        for tok, tag in zip(r["tokens"] + ["<END>"], r["ner_tags"] + ["O"]):
            if tag.startswith("B-") or tag == "O":
                if cur:
                    lexicon[tuple(t.lower() for t in cur)] = lab
                cur, lab = ([tok], tag[2:]) if tag.startswith("B-") else ([], None)
            else:
                cur.append(tok)
    max_len = max((len(k) for k in lexicon), default=1)
    preds = []
    for r in test_recs:
        toks = [t.lower() for t in r["tokens"]]
        tags, i = ["O"] * len(toks), 0
        while i < len(toks):
            hit = None
            for n in range(min(max_len, len(toks) - i), 0, -1):
                if tuple(toks[i:i + n]) in lexicon:
                    hit = (n, lexicon[tuple(toks[i:i + n])])
                    break
            if hit:
                n, lab = hit
                tags[i] = "B-" + lab
                for j in range(i + 1, i + n):
                    tags[j] = "I-" + lab
                i += n
            else:
                i += 1
        preds.append(tags)
    return preds


def tokenize_align(tok, batch):
    enc = tok(batch["tokens"], is_split_into_words=True, truncation=True, max_length=256)
    all_labels = []
    for i, tags in enumerate(batch["ner_tags"]):
        prev, labs = None, []
        for w in enc.word_ids(batch_index=i):
            if w is None or w == prev:
                labs.append(-100)
            else:
                labs.append(L2I[tags[w]])
            prev = w
        all_labels.append(labs)
    enc["labels"] = all_labels
    return enc


def train_model(train_recs, out_dir, epochs, seed):
    from datasets import Dataset
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments, set_seed)
    set_seed(seed)
    base = "dmis-lab/biobert-base-cased-v1.1"
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    ds = Dataset.from_list(train_recs).map(lambda b: tokenize_align(tok, b), batched=True,
                                           remove_columns=["tokens", "ner_tags"])
    args = TrainingArguments(output_dir=out_dir, num_train_epochs=epochs, learning_rate=2e-5,
                             per_device_train_batch_size=8, weight_decay=0.01,
                             logging_steps=50, save_strategy="no", seed=seed, report_to=[])
    Trainer(model=model, args=args, train_dataset=ds,
            data_collator=DataCollatorForTokenClassification(tok)).train()
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return out_dir


def predict(model_dir, test_recs):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir).eval()
    id2label = model.config.id2label
    preds = []
    for r in test_recs:
        enc = tok(r["tokens"], is_split_into_words=True, truncation=True,
                  max_length=256, return_tensors="pt")
        with torch.no_grad():
            ids = model(**enc).logits.argmax(-1)[0].tolist()
        tags, seen = ["O"] * len(r["tokens"]), set()
        for pos, w in enumerate(enc.word_ids()):
            if w is not None and w not in seen:
                tags[w] = id2label[ids[pos]] if isinstance(id2label, dict) else LABELS[ids[pos]]
                seen.add(w)
        preds.append(tags)
    return preds


def report(name, gold_tags, pred_tags):
    from seqeval.metrics import classification_report
    text = classification_report(gold_tags, pred_tags, digits=3, zero_division=0)
    print(f"\n=== {name} ===\n{text}")
    (OUT / f"{name.replace(' ', '_').lower()}_report.txt").write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="gold_parsed.csv")
    ap.add_argument("--weak", default="weak_labeled_dataset.csv")
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--model", default="./adeguard_eval_model")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    gold, conflicts = load_gold(a.gold)
    (OUT / "conflicting_gold_reports.json").write_text(json.dumps(conflicts, indent=2))
    train, test = make_splits(gold, load_weak(a.weak), a.test_share, a.seed)
    train_recs, test_recs = records(train), records(test)
    (OUT / "test_set.json").write_text(json.dumps(test_recs))
    if a.split_only:
        return

    gold_tags = [r["ner_tags"] for r in test_recs]
    report("Dictionary baseline", gold_tags, dictionary_baseline(train_recs, test_recs))
    if a.train:
        train_model(train_recs, a.model, a.epochs, a.seed)
    if Path(a.model).exists():
        report("BioBERT model", gold_tags, predict(a.model, test_recs))
    else:
        print(f"\nNo model at {a.model}. Run with --train to fine-tune on the train split only.")


if __name__ == "__main__":
    main()
