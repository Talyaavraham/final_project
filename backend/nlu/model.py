"""
Run time: load a model file made by train.py and predict, for one sentence,
the alert kind, the object and the number of hands, each with a probability.

Two model files, the first that loads is used (MODELS):
    model_e5.npz   heads on the e5 sentence encoder (meaning). Needs transformers and
                   the encoder downloaded once (python nlu/features.py e5).
    model.npz      heads on letter n-grams ("hash"): only numpy, always works.
NLU_MODEL=<file> forces one file.
"""
import os
import threading

import numpy as np

from .features import make_encoder

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = [os.path.join(HERE, "model_e5.npz"), os.path.join(HERE, "model.npz")]
DEFAULT_PATH = os.environ.get("NLU_MODEL")          # None = the first of MODELS that loads
HEADS = ("kind", "object", "hands")


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


class NluModel:
    def __init__(self, path):
        data = np.load(path, allow_pickle=False)
        self.path = path
        self.encoder_name = str(data["encoder"])
        self.encoder = make_encoder(self.encoder_name)
        self.heads = {}
        for h in HEADS:
            if f"{h}_W" in data:
                self.heads[h] = (data[f"{h}_W"], data[f"{h}_b"].astype(np.float32), [str(x) for x in data[f"{h}_labels"]])
        self.trained_on = int(data["n_train"]) if "n_train" in data else None

    def head(self, name, text):
        W, b, labels = self.heads[name]
        p = softmax(self.encoder.scores(text, W, b))
        i = int(p.argmax())
        return labels[i], float(p[i])

    def predict(self, text):
        out = {}
        for h in self.heads:
            out[h], out[h + "_p"] = self.head(h, text)
        out["hands"] = int(out.get("hands") or 0)
        return out


_cache = {}
_load_lock = threading.Lock()     # two requests at server start must not see a half-loaded (None) model


def load(path=DEFAULT_PATH):
    """the model, or None when there is no trained model file (or none can load).
    path=None: the first of MODELS that loads, so a computer without the e5 encoder gets the letters model."""
    with _load_lock:
        return _load(path)


def _load(path):
    if path not in _cache:
        _cache[path] = None
        for p in ([path] if path else MODELS):
            if not os.path.isfile(p):
                continue
            try:
                missing = set() if path else _kinds(MODELS[-1]) - _kinds(p)
                if missing:            # a kind of rule was added and only the letters model was retrained
                    raise ValueError(f"it does not know the kinds {sorted(missing)}: "
                                     f"retrain it (python nlu/train.py --encoder ...)")
                _cache[path] = NluModel(p)
                break
            except Exception as e:  # noqa: BLE001  (the encoder is not downloaded, no transformers...)
                print(f"[nlu] {os.path.basename(p)} not used: {e}", flush=True)
    return _cache[path]


def _kinds(path):
    """the kinds of rule a model file knows (empty when there is no such file)."""
    if not os.path.isfile(path):
        return set()
    return {str(x) for x in np.load(path, allow_pickle=False)["kind_labels"]}
