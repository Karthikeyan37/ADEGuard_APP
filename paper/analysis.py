"""Paper analyses on the fixed test set: bootstrap CIs, paired bootstrap, error types,
and data statistics. Uses the saved models; no training or tuning."""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import evaluate_ner as ev

ROOT = Path(__file__).resolve().parent.parent
gold = ev.load_gold(str(ROOT / "gold_parsed.csv"), clean=True)[0]
gold_raw = ev.load_gold(str(ROOT / "gold_parsed.csv"), clean=False)[0]
empty = ev.pd.DataFrame(columns=["text", "spans", "key"])
parts = ev.make_splits_two_stage(gold, empty, 0.3, 0.2, 42)
test, lex = ev.records(parts["test"]), ev.records(parts["train_gold"]) + ev.records(parts["val"])
G = [r["ner_tags"] for r in test]
P = {"baseline": ev.dictionary_baseline(lex, test),
     "weak_only": ev.predict(str(ROOT / "adeguard_stage1"), test),
     "two_stage": ev.predict(str(ROOT / "adeguard_ner_final"), test)}

def micro(idx, preds, mode):
    g = [G[i] for i in idx]; p = [preds[i] for i in idx]
    f = ev.strict_scores if mode == "strict" else ev.lenient_scores
    return f(g, p)["micro"]["f1"]

rng = random.Random(0); B = 2000; n = len(test)
samples = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
out = {"n_test_reports": n, "bootstrap_resamples": B, "systems": {}, "paired_vs_baseline": {}}
for name, preds in P.items():
    out["systems"][name] = {}
    for mode in ("strict", "lenient"):
        vals = sorted(micro(s, preds, mode) for s in samples)
        out["systems"][name][mode] = {"f1": micro(range(n), preds, mode),
                                      "ci95": [vals[int(.025 * B)], vals[int(.975 * B) - 1]]}
for mode in ("strict", "lenient"):
    d = [micro(s, P["two_stage"], mode) - micro(s, P["baseline"], mode) for s in samples]
    out["paired_vs_baseline"][mode] = {"mean_diff": sum(d) / B,
                                       "share_resamples_two_stage_better": sum(x > 0 for x in d) / B}

# Error types for each system (entity level, ADE and DRUG and SEVERITY)
def errors(preds):
    c = Counter()
    for g, p in zip(G, preds):
        ge, pe = ev.entities(g), ev.entities(p)
        gs, ps = set(ge), set(pe)
        for e in pe:
            if e in gs: c["exact"] += 1
            elif any(l == e[0] and e[1] < b and a < e[2] for l, a, b in ge): c["boundary"] += 1
            elif any(e[1] < b and a < e[2] for l, a, b in ge): c["wrong_type"] += 1
            else: c["spurious"] += 1
        for e in ge:
            if not any(e[1] < b and a < e[2] for l, a, b in pe): c["missed"] += 1
    return dict(c)
out["error_types"] = {k: errors(v) for k, v in P.items()}

# Data statistics
def span_stats(df):
    labs = Counter(s["label"] for sp in df["spans"] for s in sp)
    lens = [len(s["text"].split()) for sp in df["spans"] for s in sp if "text" in s]
    return {"spans": sum(labs.values()), "by_label": dict(labs),
            "mean_words_per_span": round(sum(lens) / len(lens), 2)}
out["gold_raw"] = span_stats(gold_raw); out["gold_clean"] = span_stats(gold)
out["split_sizes"] = {k: len(parts[k]) for k in ("test", "val", "train_gold")}
(Path(__file__).parent / "analysis.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: out[k] for k in ("systems", "paired_vs_baseline", "error_types", "gold_raw", "gold_clean", "split_sizes")}, indent=1))
