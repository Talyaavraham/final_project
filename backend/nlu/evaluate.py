"""
How well does a sentence become the right alert rule? Three parsers: the keyword
parser (the baseline), our model alone, and the two combined (what the server
uses, alert_rules.understand), on every test file that has sentences:

    data/test_templates.jsonl   template sentences with wrappers / words never seen in training
    data/test_handwritten.jsonl free sentences written by hand
    data/test_people.jsonl      sentences real people wrote (collect them!)

    python nlu/evaluate.py                  # all of them
    python nlu/evaluate.py --errors         # + the sentences the model got wrong
    python nlu/evaluate.py --files people_train.jsonl --errors     # another file of data/

"exact" = kind, object, hands and (where the file has it) the number of people
all right: the rule the user would get. The number of people is read by a
regular expression (alert_rules.parse_people), the same for the three parsers.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import alert_rules                      # noqa: E402
from nlu.model import load              # noqa: E402

NEEDS_OBJECT = alert_rules.NEEDS_OBJECT
WITH_OBJECT = NEEDS_OBJECT | alert_rules.OPTIONAL_OBJECT    # kinds whose object is scored ("runs with a gun")


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def keyword_predict(text):
    r = alert_rules.parse_rules(text)
    if r is None:
        return {"kind": "none", "object": "", "hands": 0}
    return {"kind": r["kind"], "object": r["object"], "hands": r.get("hands", 0) if r["kind"] == "hands_up" else 0}


def model_predict(model, text):
    p = model.predict(text)
    return {"kind": p["kind"], "object": p["object"] if p["kind"] in NEEDS_OBJECT else "",
            "hands": p["hands"] if p["kind"] == "hands_up" else 0}


def score(rows, predict):
    n = len(rows)
    kind = obj = obj_n = hands = hands_n = people = people_n = exact = 0
    errors = []
    for r in rows:
        p = predict(r["text"])
        want_obj = r["object"] if r["kind"] in WITH_OBJECT else ""
        want_hands = int(r.get("hands") or 0) if r["kind"] == "hands_up" else 0
        k_ok = p["kind"] == r["kind"]
        kind += k_ok
        if r["kind"] in NEEDS_OBJECT:
            obj_n += 1; obj += p["object"] == want_obj
        if r["kind"] == "hands_up":
            hands_n += 1; hands += p["hands"] == want_hands
        ok = k_ok and p["object"] == want_obj and p["hands"] == want_hands
        want, got = f'{r["kind"]}/{want_obj or "-"}/{want_hands}', f'{p["kind"]}/{p["object"] or "-"}/{p["hands"]}'
        if r.get("min_people"):            # sentences people wrote: "more than 3 people" -> alert from 4
            n_got = alert_rules.parse_people(r["text"]) or 1
            people_n += 1; people += n_got == r["min_people"]
            ok = ok and n_got == r["min_people"]
            want, got = f'{want} from {r["min_people"]} people', f'{got} from {n_got} people'
        exact += ok
        if not ok:
            errors.append((r["text"], want, got))
    pct = lambda a, b: f"{100 * a / b:5.1f}%" if b else "   — "
    return {"n": n, "kind": pct(kind, n), "object": pct(obj, obj_n), "hands": pct(hands, hands_n),
            "people": pct(people, people_n), "exact": pct(exact, n), "right": exact}, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--files", nargs="*", default=["test_templates.jsonl", "test_handwritten.jsonl", "test_people.jsonl",
                                                    "test_people_batch2.jsonl"],
                    help="files of nlu/data to score")
    args = ap.parse_args()
    model = load(os.path.abspath(args.model)) if args.model else load()
    alert_rules._nlu = lambda: model            # "combined" uses the model that is being scored
    if model is not None:
        print(f"model: {os.path.basename(model.path)}, encoder {model.encoder_name}, "
              f"thresholds {alert_rules.thresholds(model.encoder_name)}")
    if model is None:
        print("no trained model (nlu/model.npz): run  python nlu/train.py  first. Showing the keyword baseline only.")
    print(f"{'test set':24s} {'parser':8s} {'n':>4s} {'kind':>7s} {'object':>7s} {'hands':>7s} {'people':>7s} {'exact':>7s}")
    for f in args.files:
        path = os.path.join(HERE, "data", f)
        if not os.path.isfile(path):
            continue
        rows = read(path)
        if not rows:
            print(f"{f:24s} (empty: add sentences people wrote)")
            continue
        parsers = [("keywords", keyword_predict)]
        if model:
            parsers.append(("model", lambda t: model_predict(model, t)))
            parsers.append(("combined", lambda t: alert_rules.understand(t)))   # what the server uses
        for name, fn in parsers:
            s, errors = score(rows, fn)
            print(f"{f:24s} {name:8s} {s['n']:4d} {s['kind']:>7s} {s['object']:>7s} {s['hands']:>7s} {s['people']:>7s} {s['exact']:>7s}"
                  + (f"  ({s['right']} of {s['n']})" if s["n"] < 100 else ""))
            if args.errors and name == ("combined" if model else "keywords") and errors:
                for text, want, got in errors[:40]:
                    print(f"      ✗ {text}   want {want}  got {got}")
    print("\nkind/object/hands/people = accuracy of each part; exact = the whole rule right")


if __name__ == "__main__":
    main()
