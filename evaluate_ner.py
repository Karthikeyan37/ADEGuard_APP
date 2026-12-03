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


STRIP_CHARS = " \t\n\r\"'.,;:!?"


def clean_spans(text, spans):
    """Fixed, mechanical clean-up of hand labels (decided before looking at model output).

    1. Trim surrounding whitespace, quotes and sentence punctuation from each span.
    2. Drop spans with fewer than two letters or digits (e.g. 's"').
    3. Drop exact duplicates.
    4. Where spans overlap, keep the longest one (ties: the earliest).
    """
    out = []
    for s in spans:
        if not isinstance(s, dict) or s.get("label") not in ("ADE", "DRUG", "SEVERITY"):
            continue
        if s.get("start") is None or s.get("end") is None:
            continue
        st, en = int(s["start"]), int(s["end"])
        while st < en and text[st] in STRIP_CHARS:
            st += 1
        while en > st and text[en - 1] in STRIP_CHARS:
            en -= 1
        if sum(c.isalnum() for c in text[st:en]) < 2:
            continue
        out.append({"text": text[st:en], "start": st, "end": en, "label": s["label"]})
    out.sort(key=lambda s: (-(s["end"] - s["start"]), s["start"]))
    kept = []
    for s in out:
        if all(s["end"] <= k["start"] or s["start"] >= k["end"] for k in kept):
            kept.append(s)
    return sorted(kept, key=lambda s: s["start"])


def load_gold(path, clean=False):
    df = pd.read_csv(path)
    df["spans"] = df["labels"].apply(parse_spans)
    if clean:
        before = sum(len(s) for s in df["spans"])
        df["spans"] = [clean_spans(str(t), s) for t, s in zip(df["text"], df["spans"])]
        print(f"Gold clean-up: {before} spans -> {sum(len(s) for s in df['spans'])} spans")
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


def make_splits_two_stage(gold, weak, test_share, val_share, seed):
    """Same test reports as make_splits (same shuffle); validation is cut from the rest."""
    keys = gold["key"].tolist()
    random.Random(seed).shuffle(keys)
    n_test = max(1, int(len(keys) * test_share))
    n_val = max(1, int((len(keys) - n_test) * val_share))
    test_keys, val_keys = set(keys[:n_test]), set(keys[n_test:n_test + n_val])
    held_out = test_keys | val_keys
    parts = {
        "test": gold[gold["key"].isin(test_keys)],
        "val": gold[gold["key"].isin(val_keys)],
        "train_gold": gold[~gold["key"].isin(held_out)],
        "weak": weak[~weak["key"].isin(held_out)],
    }
    print(f"Test {len(parts['test'])}, validation {len(parts['val'])}, gold train "
          f"{len(parts['train_gold'])}, weak train {len(parts['weak'])} "
          f"(removed {weak['key'].isin(held_out).sum()} weak reports matching test/validation)")
    return parts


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


BASE_MODEL = "dmis-lab/biobert-base-cased-v1.1"


def train_model(train_recs, out_dir, epochs, seed, batch_size=8, bf16=False,
                base=BASE_MODEL, lr=2e-5):
    from datasets import Dataset
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer,
                              TrainingArguments, set_seed)
    set_seed(seed)
    # The base repo ships no tokenizer config, so BERT would default to lowercasing
    # and discard the case information this cased model was pretrained with.
    tok = AutoTokenizer.from_pretrained(base, do_lower_case=False)
    model = AutoModelForTokenClassification.from_pretrained(
        base, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I)
    ds = Dataset.from_list(train_recs).map(lambda b: tokenize_align(tok, b), batched=True,
                                           remove_columns=["tokens", "ner_tags"])
    args = TrainingArguments(output_dir=out_dir, num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=batch_size, weight_decay=0.01, bf16=bf16,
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


def entities(tags):
    """(label, start, end) token spans from BIO tags; a stray I- starts a new entity."""
    ents, i = [], 0
    while i < len(tags):
        if tags[i] == "O":
            i += 1
            continue
        lab, j = tags[i][2:], i + 1
        while j < len(tags) and tags[j] == "I-" + lab:
            j += 1
        ents.append((lab, i, j))
        i = j
    return ents


def _prf(tp_p, n_p, tp_r, n_g):
    p = tp_p / n_p if n_p else 0.0
    r = tp_r / n_g if n_g else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def lenient_scores(gold_tags, pred_tags):
    """Lenient match: a predicted entity counts if it overlaps a gold entity of the same type."""
    stats = {}
    for g, p in zip(gold_tags, pred_tags):
        ge, pe = entities(g), entities(p)
        for lab, s, e in pe:
            st = stats.setdefault(lab, [0, 0, 0, 0])
            st[1] += 1
            st[0] += any(l == lab and s < ge_ and gs < e for l, gs, ge_ in ge)
        for lab, s, e in ge:
            st = stats.setdefault(lab, [0, 0, 0, 0])
            st[3] += 1
            st[2] += any(l == lab and s < pe_ and ps < e for l, ps, pe_ in pe)
    out = {lab: dict(zip(("precision", "recall", "f1"), _prf(*v)), support=v[3])
           for lab, v in sorted(stats.items())}
    tot = [sum(v[i] for v in stats.values()) for i in range(4)]
    out["micro"] = dict(zip(("precision", "recall", "f1"), _prf(*tot)), support=tot[3])
    return out


def strict_scores(gold_tags, pred_tags):
    from seqeval.metrics import classification_report
    rep = classification_report(gold_tags, pred_tags, output_dict=True, zero_division=0)
    out = {k: {"precision": v["precision"], "recall": v["recall"], "f1": v["f1-score"],
               "support": int(v["support"])}
           for k, v in rep.items() if k in ("ADE", "DRUG", "SEVERITY")}
    m = rep["micro avg"]
    out["micro"] = {"precision": m["precision"], "recall": m["recall"], "f1": m["f1-score"],
                    "support": int(m["support"])}
    return out


def report(name, gold_tags, pred_tags):
    from seqeval.metrics import classification_report
    text = classification_report(gold_tags, pred_tags, digits=3, zero_division=0)
    len_ = lenient_scores(gold_tags, pred_tags)
    text += "\nLenient (overlap, same type):\n" + "\n".join(
        f"{k:>10}  P {v['precision']:.3f}  R {v['recall']:.3f}  F1 {v['f1']:.3f}  n={v['support']}"
        for k, v in len_.items())
    print(f"\n=== {name} ===\n{text}")
    (OUT / f"{name.replace(' ', '_').lower()}_report.txt").write_text(text)
    return {"strict": strict_scores(gold_tags, pred_tags), "lenient": len_}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="gold_parsed.csv")
    ap.add_argument("--weak", default="weak_labeled_dataset.csv")
    ap.add_argument("--test-share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--bf16", action="store_true", help="mixed precision (needs a GPU with bf16)")
    ap.add_argument("--model", default="./adeguard_eval_model")
    ap.add_argument("--clean-gold", action="store_true", help="apply clean_spans to hand labels")
    ap.add_argument("--two-stage", action="store_true",
                    help="stage 1 on weak labels, stage 2 on gold train; select on validation")
    ap.add_argument("--val-share", type=float, default=0.2)
    ap.add_argument("--stage1-dir", default="./adeguard_stage1")
    ap.add_argument("--reuse-stage1", action="store_true")
    ap.add_argument("--stage2-epochs", default="5,10,20")
    ap.add_argument("--stage2-lr", type=float, default=3e-5)
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    if a.two_stage:
        return main_two_stage(a)
    gold, conflicts = load_gold(a.gold, clean=a.clean_gold)
    (OUT / "conflicting_gold_reports.json").write_text(json.dumps(conflicts, indent=2))
    train, test = make_splits(gold, load_weak(a.weak), a.test_share, a.seed)
    train_recs, test_recs = records(train), records(test)
    (OUT / "test_set.json").write_text(json.dumps(test_recs))
    if a.split_only:
        return

    gold_tags = [r["ner_tags"] for r in test_recs]
    report("Dictionary baseline", gold_tags, dictionary_baseline(train_recs, test_recs))
    if a.train:
        train_model(train_recs, a.model, a.epochs, a.seed, a.batch_size, a.bf16)
    if Path(a.model).exists():
        report("BioBERT model", gold_tags, predict(a.model, test_recs))
    else:
        print(f"\nNo model at {a.model}. Run with --train to fine-tune on the train split only.")


def main_two_stage(a):
    import shutil
    gold, conflicts = load_gold(a.gold, clean=a.clean_gold)
    (OUT / "conflicting_gold_reports.json").write_text(json.dumps(conflicts, indent=2))
    parts = make_splits_two_stage(gold, load_weak(a.weak), a.test_share, a.val_share, a.seed)
    (OUT / "split_keys.json").write_text(json.dumps(
        {k: parts[k]["key"].tolist() for k in ("test", "val", "train_gold")}, indent=1))
    test_recs, val_recs = records(parts["test"]), records(parts["val"])
    gold_train_recs = records(parts["train_gold"])
    (OUT / "test_set.json").write_text(json.dumps(test_recs))

    # Stage 1: weak labels only.
    if not (a.reuse_stage1 and Path(a.stage1_dir).exists()):
        train_model(records(parts["weak"]), a.stage1_dir, a.epochs, a.seed, a.batch_size, a.bf16)

    # Stage 2 selection on the validation set only.
    val_tags = [r["ner_tags"] for r in val_recs]
    selection = {}
    for ep in [int(x) for x in a.stage2_epochs.split(",")]:
        tmp = f"{a.model}_val_ep{ep}"
        train_model(gold_train_recs, tmp, ep, a.seed, 8, a.bf16, base=a.stage1_dir, lr=a.stage2_lr)
        selection[ep] = report(f"Validation stage2 {ep} epochs", val_tags, predict(tmp, val_recs))
        shutil.rmtree(tmp, ignore_errors=True)
    best = max(selection, key=lambda e: (selection[e]["strict"]["micro"]["f1"],
                                         selection[e]["lenient"]["micro"]["f1"], -e))
    print(f"\nSelected stage-2 epochs on validation: {best}")

    # Final model: stage 2 on gold train + validation with the selected setting.
    train_model(gold_train_recs + val_recs, a.model, best, a.seed, 8, a.bf16,
                base=a.stage1_dir, lr=a.stage2_lr)

    # Test set: evaluated once.
    test_tags = [r["ner_tags"] for r in test_recs]
    lexicon_recs = gold_train_recs + val_recs
    results = {
        "dictionary_baseline": report("TEST Dictionary baseline", test_tags,
                                      dictionary_baseline(lexicon_recs, test_recs)),
        "biobert_weak_only": report("TEST BioBERT weak only", test_tags,
                                    predict(a.stage1_dir, test_recs)),
        "biobert_two_stage": report("TEST BioBERT two-stage", test_tags,
                                    predict(a.model, test_recs)),
    }
    meta = {"n_test": len(test_recs), "n_val": len(val_recs), "n_gold_train": len(gold_train_recs),
            "n_weak_train": len(parts["weak"]), "stage1_epochs": a.epochs,
            "stage1_batch_size": a.batch_size, "stage2_epochs_selected": best,
            "stage2_lr": a.stage2_lr, "clean_gold": a.clean_gold, "seed": a.seed,
            "validation_selection": {e: {m: s[m]["micro"]["f1"] for m in ("strict", "lenient")}
                                     for e, s in selection.items()}}
    (OUT / "results.json").write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print("\nWrote eval_outputs/results.json")


if __name__ == "__main__":
    main()
