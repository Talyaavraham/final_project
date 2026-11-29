"""
Sentences that real people wrote -> data/test_people.jsonl, for nlu/evaluate.py.

They fill the Sheet "משפטים להתרעות: בדיקת הבנת השפה" (one sentence a row, and from dropdowns what they
meant). Download its sheet "משפטים" as CSV (the page's download menu) and:

    python nlu/import_people.py ~/Downloads/משפטים.csv
    python nlu/evaluate.py --errors

Rows with no sentence or no "what you meant" are skipped (and counted). An object the system does not
know ("חפץ אחר") makes the expected answer "none": the right behaviour is to refuse, not to guess.
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "test_people.jsonl")

KIND = {"רואים חפץ": "object", "מחזיק חפץ": "hold", "מרים חפץ": "raise_object", "מרים ידיים": "hands_up",
        "כמה אנשים": "person", "מצית אש": "ignite", "חוטף / לוקח חפץ": "snatch",
        "משהו אחר (המערכת לא יודעת)": "none"}
OBJECT = {"סכין": "knife", "אקדח": "gun", "תיק": "bag", "טלפון": "cell phone", "בקבוק": "bottle",
          "מספריים": "scissors", "מחבט": "baseball bat", "כוס": "cup", "מחשב נייד": "laptop",
          "מטרייה": "umbrella", "ספר": "book", "אש / עשן": "fire", "חפץ אחר": None}
HANDS = {"יד אחת": 1, "שתי ידיים": 2}
NEEDS_OBJECT = {"object", "hold", "raise_object", "snatch"}


def _short_keys(r):
    """headers may carry a note in brackets ("כמה ידיים (רק ל'מרים ידיים')"): key them by the words before it."""
    return {(k or "").split("(")[0].strip(): v for k, v in r.items()}


def convert(rows):
    """rows: dicts keyed by the Sheet's headers -> (records, skipped reasons)."""
    out, skipped = [], []
    for i, r in enumerate(rows, start=2):
        r = _short_keys(r)
        text = (r.get("המשפט, במילים שלך") or "").strip()
        meant = (r.get("מה התכוונת") or "").strip()
        if not text:
            continue
        if meant not in KIND:
            skipped.append((i, text, "no 'what you meant'" if not meant else f"unknown choice {meant!r}"))
            continue
        kind = KIND[meant]
        obj_he = (r.get("איזה חפץ") or "").strip()
        # an object typed in by hand ("חבילה", "בגדים שחורים") is one the system has no detector for: like "חפץ אחר"
        obj = OBJECT.get(obj_he.rstrip("\\ "), None) if obj_he else ""
        if kind in NEEDS_OBJECT:
            if obj is None:                      # an object the system has no detector for: it should refuse
                kind, obj = "none", ""
            elif not obj:
                skipped.append((i, text, "the action needs an object, none chosen"))
                continue
        rec = {"text": text, "kind": kind, "object": obj if kind in NEEDS_OBJECT else "",
               "hands": HANDS.get((r.get("כמה ידיים") or "").strip(), 2) if kind == "hands_up" else 0,
               "author": (r.get("מי כתב") or "").strip()}
        if kind == "person":
            try:
                rec["min_people"] = int(float((r.get("כמה אנשים") or "").strip()))
            except ValueError:
                pass
        out.append(rec)
    return out, skipped


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8-sig", newline="") as f:
        recs, skipped = convert(list(csv.DictReader(f)))
    with open(OUT, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    authors = {r["author"] for r in recs if r["author"]}
    print(f"{len(recs)} sentences from {len(authors)} people -> {OUT}")
    for i, text, why in skipped:
        print(f"  skipped row {i}: {why}: {text}")


if __name__ == "__main__":
    main()
