"""
Sentence -> feature vector, for our own alert-request model.

Encoders, same interface (encode(texts) -> rows to score):

* "hash"  (default): character n-grams (2-5) and words, hashed into D buckets,
          log term frequency, L2-normalised. No vocabulary file, no download,
          runs on any CPU in microseconds. Hebrew words are also added with
          their one-letter prefixes stripped (ו/ה/ש/ב/ל/מ/כ, כש), so "כשמישהו"
          shares features with "מישהו".
* "e5"    (what the server uses when it is downloaded): multilingual-e5-base,
          a sentence encoder from Hugging Face that knows meaning, Hebrew and
          English. Chosen on 2026-11-29 out of seven (results/eval_2026-11-29_encoders.txt).
          Needs `transformers` and a one-time 1.1 GB download:
          python nlu/train.py --encoder e5   (or  python nlu/features.py e5)
* "minilm", "mpnet", "labse", "e5-small": the other encoders that were measured.

Kept free of scikit-learn so the server only needs numpy at run time.
"""
import os
import re
import zlib

import numpy as np

HASH_DIM = 1 << 16
HE_PREFIXES = ("כש", "וכש", "ש", "ה", "ו", "ב", "ל", "מ", "כ")
# name -> (Hugging Face repo, how the sentence vector is pooled, the prefix the model was trained with)
SENTENCE_ENCODERS = {
    "e5":       ("intfloat/multilingual-e5-base", "mean", "query: "),
    "e5-small": ("intfloat/multilingual-e5-small", "mean", "query: "),
    "minilm":   ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "mean", ""),
    "mpnet":    ("sentence-transformers/paraphrase-multilingual-mpnet-base-v2", "mean", ""),
    "labse":    ("sentence-transformers/LaBSE", "cls+dense", ""),
}
ENCODERS = ["hash"] + list(SENTENCE_ENCODERS)
FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
         "model.safetensors", "2_Dense/config.json", "2_Dense/model.safetensors"]     # no pickle files


def normalise(text: str) -> str:
    text = text.lower().replace("״", '"').replace("׳", "'")
    text = re.sub(r"\d+(\.\d+)?", " 0 ", text)            # numbers are read by regex, not learnt
    text = re.sub(r"[^\w֐-׿' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _strip_prefix(w):
    for p in HE_PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2 and re.match(r"[֐-׿]", w):
            return w[len(p):]
    return None


def tokens(text: str):
    """the strings that become features: words, prefix-stripped Hebrew words,
    word pairs and character n-grams."""
    t = normalise(text)
    words = t.split()
    out = ["w:" + w for w in words]
    out += ["s:" + s for s in (_strip_prefix(w) for w in words) if s]
    out += ["b:" + a + "_" + b for a, b in zip(words, words[1:])]
    padded = " " + t + " "
    for n in (2, 3, 4, 5):
        out += ["c:" + padded[i:i + n] for i in range(len(padded) - n + 1)]
    return out


def hash_features(text: str, dim: int = HASH_DIM):
    """-> (indices, values): one sparse, L2-normalised row."""
    counts = {}
    for tok in tokens(text):
        h = zlib.crc32(tok.encode("utf-8")) % dim
        counts[h] = counts.get(h, 0) + 1
    if not counts:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    idx = np.fromiter(counts.keys(), np.int64)
    val = np.log1p(np.fromiter(counts.values(), np.float32))
    val /= np.linalg.norm(val)
    return idx, val


class HashEncoder:
    name = "hash"

    def __init__(self, dim: int = HASH_DIM):
        self.dim = dim

    def sparse_matrix(self, texts):
        """scipy CSR matrix for training (scipy comes with scikit-learn)."""
        from scipy.sparse import csr_matrix
        rows, cols, vals = [], [], []
        for i, t in enumerate(texts):
            idx, val = hash_features(t, self.dim)
            rows += [i] * len(idx)
            cols += idx.tolist()
            vals += val.tolist()
        return csr_matrix((vals, (rows, cols)), shape=(len(texts), self.dim), dtype=np.float32)

    def scores(self, text, W, b):
        """W: (dim, classes), b: (classes,) -> scores of one sentence."""
        idx, val = hash_features(text, self.dim)
        return val @ W[idx].astype(np.float32) + b


def fetch(name):
    """download an encoder into the Hugging Face cache (once) -> its folder."""
    from huggingface_hub import snapshot_download
    try:                                   # Windows certificate store (antivirus / campus networks)
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    return snapshot_download(SENTENCE_ENCODERS[name][0], allow_patterns=FILES)


def local_folder(name):
    """the encoder's folder if it was already downloaded, else None. Never touches the network."""
    from huggingface_hub import snapshot_download
    try:
        path = snapshot_download(SENTENCE_ENCODERS[name][0], allow_patterns=FILES, local_files_only=True)
    except Exception:  # noqa: BLE001
        return None
    return path if os.path.isfile(os.path.join(path, "model.safetensors")) else None


class SentenceEncoder:
    """a pretrained multilingual sentence encoder: text -> one L2-normalised vector."""

    def __init__(self, name: str, download: bool = False):
        from transformers import AutoModel, AutoTokenizer
        self.name = name
        _, self.pool, self.prefix = SENTENCE_ENCODERS[name]
        path = local_folder(name) or (fetch(name) if download else None)
        if path is None:
            raise FileNotFoundError(f"encoder '{name}' is not downloaded: run  python nlu/features.py {name}")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModel.from_pretrained(path, use_safetensors=True).eval()
        self.dense = None
        if self.pool == "cls+dense":
            from safetensors.torch import load_file
            d = load_file(os.path.join(path, "2_Dense", "model.safetensors"))
            self.dense = (d["linear.weight"], d["linear.bias"])
        self._last = (None, None)

    def embed(self, texts):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = self.tok([self.prefix + t for t in texts[i:i + 64]], padding=True, truncation=True,
                               max_length=64, return_tensors="pt")
                h = self.model(**enc).last_hidden_state
                if self.pool == "mean":
                    m = enc["attention_mask"].unsqueeze(-1).float()
                    e = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
                else:
                    e = torch.tanh(h[:, 0] @ self.dense[0].T + self.dense[1])
                out.append(torch.nn.functional.normalize(e, dim=1).numpy())
        return np.concatenate(out).astype(np.float32)

    def sparse_matrix(self, texts):      # dense, but the same name keeps train.py simple
        return self.embed(texts)

    def scores(self, text, W, b):
        if self._last[0] != text:        # the three heads score the same sentence: encode it once
            self._last = (text, self.embed([text])[0])
        return self._last[1] @ W.astype(np.float32) + b


def make_encoder(name: str, download: bool = False):
    """download=True (training) fetches a missing encoder; the server never downloads."""
    if name == "hash":
        return HashEncoder()
    if name in SENTENCE_ENCODERS:
        return SentenceEncoder(name, download)
    raise ValueError(f"unknown encoder {name!r} ({' / '.join(ENCODERS)})")


if __name__ == "__main__":               # python nlu/features.py e5   -> download the encoder
    import sys
    for n in sys.argv[1:] or ["e5"]:
        print(n, "->", fetch(n))
