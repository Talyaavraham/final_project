"""
Train our alert-request model: three small classifiers (logistic regression)
on top of a sentence encoder.

    kind    object / hold / raise_object / hands_up / person / none
    object  which detector class (only sentences that need an object)
    hands   1 or 2 (only hands_up sentences)

    pip install scikit-learn
    python nlu/make_dataset.py                       # the template sentences
    python nlu/train.py                              # -> nlu/model.npz  (encoder: hash, seconds on a CPU)
    python nlu/train.py --encoder e5                 # -> nlu/model_e5.npz  (sentence encoder that knows meaning;
                                                     #    1.1 GB download the first time, ~5 minutes on a CPU)
    python nlu/train.py --extra FILE FILE@10         # other extra files; "@10" = each sentence counts as 10

By default two extra files are added when they exist (data/):
    train_people_style.jsonl    template sentences in the phrasings people used (make_dataset.py)
    people_train.jsonl@10       the training part of the sentences people wrote (import_people.py)
    python nlu/evaluate.py                           # how good is it?
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from nlu.features import ENCODERS, make_encoder          # noqa: E402

NEEDS_OBJECT = {"object", "hold", "raise_object"}
KEYWORDS_ONLY = {"run", "approach"}      # = alert_rules.OPTIONAL_OBJECT (a test checks they match)


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


PEOPLE_WEIGHT = 10          # 16 sentences next to 16,000 template sentences
DEFAULT_EXTRA = ["train_people_style.jsonl", f"people_train.jsonl@{PEOPLE_WEIGHT}"]


def fit_head(X, y, C, weight, dtype=np.float16):
    from sklearn.linear_model import LogisticRegression
    labels = sorted(set(y))
    if len(labels) == 1:                   # one class only: constant head
        return np.zeros((X.shape[1], 1), dtype), np.zeros(1, np.float32), labels
    clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    clf.fit(X, y, sample_weight=weight)
    W, b = clf.coef_.T, clf.intercept_
    if W.shape[1] == 1:                    # binary: sklearn keeps one column
        W, b = np.hstack([-W, W]), np.array([-b[0], b[0]])
    return W.astype(dtype), b.astype(np.float32), [str(c) for c in clf.classes_]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=os.path.join(HERE, "data", "train.jsonl"))
    ap.add_argument("--extra", nargs="*", default=None,
                    help='more training files (same format), "FILE@W" = weight W per sentence; '
                         "default: the people files of nlu/data that exist")
    ap.add_argument("--encoder", default="hash", choices=ENCODERS)
    ap.add_argument("--C", type=float, default=10.0, help="inverse regularisation strength")
    ap.add_argument("--out", default=None, help="default: model.npz for hash, model_<encoder>.npz otherwise")
    args = ap.parse_args()
    if args.out is None:
        args.out = os.path.join(HERE, "model.npz" if args.encoder == "hash" else f"model_{args.encoder}.npz")

    rows = read(args.train)
    weight = [1.0] * len(rows)
    extra = args.extra
    if extra is None:
        extra = [os.path.join(HERE, "data", e) for e in DEFAULT_EXTRA]
        extra = [e for e in extra if os.path.isfile(e.partition("@")[0])]
    for e in extra:
        path, _, w = e.partition("@")
        more = read(path)
        rows += more
        weight += [float(w or 1)] * len(more)
        print(f"+ {len(more)} sentences from {os.path.basename(path)}" + (f" (weight {w})" if w else ""))
    # "run" / "approach" (2026-11-29) are decided by the keywords alone (alert_rules._understand), so no model
    # learns them: every model file then knows the same kinds and the server keeps using the e5 model.
    keep = [i for i, r in enumerate(rows) if r["kind"] not in KEYWORDS_ONLY]
    if len(keep) < len(rows):
        print(f"- {len(rows) - len(keep)} sentences of {sorted(KEYWORDS_ONLY)} left out (the keywords decide those)")
    rows, weight = [rows[i] for i in keep], [weight[i] for i in keep]
    weight = np.array(weight, np.float32)
    t0 = time.time()
    enc = make_encoder(args.encoder, download=True)
    X = enc.sparse_matrix([r["text"] for r in rows])
    print(f"{len(rows)} sentences encoded with '{args.encoder}' in {time.time() - t0:.1f}s")

    # half precision keeps the 65,536-row letters model small; a sentence encoder's heads are a few kB anyway
    dtype = np.float16 if args.encoder == "hash" else np.float32
    out = {"encoder": np.array(args.encoder), "n_train": np.array(len(rows))}
    heads = {
        "kind": [i for i in range(len(rows))],
        "object": [i for i, r in enumerate(rows) if r["kind"] in NEEDS_OBJECT],
        "hands": [i for i, r in enumerate(rows) if r["kind"] == "hands_up"],
    }
    for name, idx in heads.items():
        y = [str(rows[i][name]) for i in idx]
        W, b, labels = fit_head(X[idx], y, args.C, weight[idx], dtype)
        out[f"{name}_W"], out[f"{name}_b"], out[f"{name}_labels"] = W, b, np.array(labels)
        print(f"  {name:6s} {len(idx):5d} sentences, {len(labels)} labels: {', '.join(labels)}")
    np.savez_compressed(args.out, **out)
    print(f"saved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
