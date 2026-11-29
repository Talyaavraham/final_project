"""
Which sentence encoder should read alert requests? The same three heads (nlu/train.py) are trained on each
encoder, and on letters + encoder in one vector ("hash+e5"), and scored the way nlu/evaluate.py scores.

Choose on one half, report on the other: every test sentence goes to "dev" or "report" by a hash of its
text. The thresholds of alert_rules.understand are chosen per encoder on dev; the encoder is chosen on dev;
the number to quote is the report half.

    python nlu/compare_encoders.py                       # hash, e5, hash+e5
    python nlu/compare_encoders.py minilm hash+minilm mpnet hash+mpnet labse e5-small
The sentence vectors are kept in nlu/.cache/ (a few minutes per encoder on a CPU the first time).
Results of 2026-11-29: results/eval_2026-11-29_encoders.txt
"""
import glob
import itertools
import json
import os
import sys
import zlib

import numpy as np
from scipy.sparse import csr_matrix, hstack

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import alert_rules                                              # noqa: E402
from nlu import evaluate, train                                 # noqa: E402
from nlu.features import HashEncoder, make_encoder              # noqa: E402

DATA, CACHE = os.path.join(HERE, "data"), os.path.join(HERE, ".cache")
FILES = ["test_templates.jsonl", "test_handwritten.jsonl", "test_people.jsonl", "test_people_batch2.jsonl"]
GRID = [(s, o) for s, o in itertools.product((0.3, 0.4, 0.5, 0.6), (0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) if o >= s]
C = 10.0


def half(text):
    return "dev" if zlib.crc32(("split:" + text).encode("utf-8")) % 2 == 0 else "report"


def all_texts():
    seen = {}
    for path in sorted(glob.glob(os.path.join(DATA, "*.jsonl"))):
        for r in train.read(path):
            seen.setdefault(r["text"], len(seen))
    return seen


def vectors(name, pos):
    """text -> row of the cached matrix of this encoder."""
    os.makedirs(CACHE, exist_ok=True)
    path, listed = os.path.join(CACHE, f"{name}.npy"), os.path.join(CACHE, f"{name}.json")
    texts = list(pos)
    if os.path.isfile(path) and os.path.isfile(listed) and json.load(open(listed, encoding="utf-8")) == texts:
        return np.load(path)
    print(f"encoding {len(texts)} sentences with '{name}'...", flush=True)
    E = make_encoder(name, download=True).embed(texts)
    np.save(path, E)
    json.dump(texts, open(listed, "w", encoding="utf-8"), ensure_ascii=False)
    return E


class Model:
    """one encoder (or letters + encoder) with its three heads; predict() as nlu.model.NluModel."""

    def __init__(self, key, rows, weight, pos):
        self.letters = HashEncoder() if key.split("+")[0] == "hash" else None
        dense = key.split("+")[-1]
        self.E = vectors(dense, pos) if dense != "hash" else None
        self.encoder_name, self.pos, self.seen = key, pos, {}
        X = self.features([r["text"] for r in rows])
        self.heads = {}
        for name, idx in {"kind": list(range(len(rows))),
                          "object": [i for i, r in enumerate(rows) if r["kind"] in train.NEEDS_OBJECT],
                          "hands": [i for i, r in enumerate(rows) if r["kind"] == "hands_up"]}.items():
            W, b, labels = train.fit_head(X[idx], [str(rows[i][name]) for i in idx], C, weight[idx], np.float32)
            self.heads[name] = (W, b, labels)

    def features(self, texts):
        parts = [self.letters.sparse_matrix(texts)] if self.letters else []
        if self.E is not None:
            e = self.E[[self.pos[t] for t in texts]]
            parts.append(csr_matrix(e) if self.letters else e)
        return hstack(parts).tocsr() if len(parts) > 1 else parts[0]

    def predict(self, text):
        if text not in self.seen:
            x, out = self.features([text]), {}
            for h, (W, b, labels) in self.heads.items():
                z = np.asarray(x @ W).ravel() + b
                p = np.exp(z - z.max())
                p /= p.sum()
                out[h], out[h + "_p"] = labels[int(p.argmax())], float(p.max())
            out["hands"] = int(out.get("hands") or 0)
            self.seen[text] = out
        return self.seen[text]


def main():
    keys = sys.argv[1:] or ["hash", "e5", "hash+e5"]
    rows = train.read(os.path.join(DATA, "train.jsonl"))
    weight = [1.0] * len(rows)
    for e in train.DEFAULT_EXTRA:
        name, _, w = e.partition("@")
        more = train.read(os.path.join(DATA, name))
        rows += more
        weight += [float(w or 1)] * len(more)
    weight = np.array(weight, np.float32)
    pos = all_texts()
    parts = {h: {f: [r for r in train.read(os.path.join(DATA, f)) if half(r["text"]) == h] for f in FILES}
             for h in ("dev", "report")}
    n = {h: sum(len(rs) for rs in parts[h].values()) for h in parts}
    right = lambda h, predict: sum(evaluate.score(rs, predict)[0]["right"] for rs in parts[h].values() if rs)
    print(f"{len(rows)} training sentences; dev half {n['dev']} test sentences, report half {n['report']}")
    print(f"{'encoder':14s} {'':22s} {'dev':>9s} {'report':>9s}")
    saved = (alert_rules.SENTENCE_SURE, alert_rules.SENTENCE_OVERRIDE, alert_rules.MODEL_SURE, alert_rules.MODEL_OVERRIDE)
    for key in keys:
        m = Model(key, rows, weight, pos)
        alert_rules._nlu = lambda m=m: m
        alone = lambda t: evaluate.model_predict(m, t)
        print(f"{key:14s} {'model alone':22s} {right('dev', alone):5d}     {right('report', alone):5d}", flush=True)
        best = None
        for s, o in GRID:
            alert_rules.SENTENCE_SURE, alert_rules.SENTENCE_OVERRIDE = s, o
            alert_rules.MODEL_SURE, alert_rules.MODEL_OVERRIDE = s, o            # the "hash" row uses these
            d = right("dev", alert_rules.understand)
            if best is None or d > best[0]:
                best = (d, s, o, right("report", alert_rules.understand))
        print(f"{'':14s} {'+ keywords, ' + str(best[1]) + '/' + str(best[2]):22s} {best[0]:5d}     {best[3]:5d}   "
              f"({100 * best[3] / n['report']:.1f}%)", flush=True)
    (alert_rules.SENTENCE_SURE, alert_rules.SENTENCE_OVERRIDE, alert_rules.MODEL_SURE, alert_rules.MODEL_OVERRIDE) = saved


if __name__ == "__main__":
    main()
