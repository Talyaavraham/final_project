"""
Sentences that real people wrote -> training and test files for our alert-request model.

They fill the Sheet "משפטים להתרעות: בדיקת הבנת השפה" (one sentence a row, and from dropdowns what they
meant). Download its sheet "משפטים" as CSV (the page's download menu) and:

    python nlu/import_people.py ~/Downloads/משפטים.csv     # keeps a copy as data/people_sheet.csv
    python nlu/import_people.py                             # again, from data/people_sheet.csv
    python nlu/make_dataset.py && python nlu/train.py && python nlu/evaluate.py --errors

It writes two files, and a sentence is never in both:

    data/people_train.jsonl   added to training (train.py takes it by default)
    data/test_people.jsonl    test only, scored by evaluate.py

The split is by kind of rule: within each kind the sentences are ordered by a hash of their text and
2 of every 5 go to the test file, so every kind with at least two sentences is tested. Nothing about
how the system answers a sentence decides where it goes. When the sheet grows, run this again and
retrain: a sentence may change side, and the model is always trained from scratch.

How the sheet is read:
  * rows with no sentence or no "what you meant" are skipped (and counted).
  * an object the system does not know ("חפץ אחר", or one typed in by hand: "חבילה") makes the expected
    answer "none": the right behaviour is to refuse, not to guess.
  * "how many people" is the number in "more than N" (the sheet has 3 for "4 אנשים ומעלה"): the rule
    alerts from N + 1 people ("min_people"). Empty = 1 person.
  * a snatch sentence without an object gets "bag" (what alert_rules.make_rule does); another action
    that needs an object and has none is skipped.
  * "מצית אש" on a sentence that only asks to SEE fire or smoke ("תחפש אש", "if you see a fire") becomes
    an object rule, FIRE_AS_OBJECT below.
"""
import csv
import json
import os
import shutil
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import alert_rules                      # noqa: E402

DATA = os.path.join(HERE, "data")
SHEET = os.path.join(DATA, "people_sheet.csv")
TRAIN = os.path.join(DATA, "people_train.jsonl")
OUT = os.path.join(DATA, "test_people.jsonl")
TEST_SLOTS = (1, 3)         # of every 5 sentences of a kind (in hash order), these go to the test file

KIND = {"רואים חפץ": "object", "מחזיק חפץ": "hold", "מרים חפץ": "raise_object", "מרים ידיים": "hands_up",
        "כמה אנשים": "person", "מצית אש": "ignite", "חוטף / לוקח חפץ": "snatch",
        "משהו אחר (המערכת לא יודעת)": "none",
        # 2026-11-29: two kinds of rule added after the first sentences were labelled (alert_rules run / approach)
        "רץ": "run", "מתקרב לאדם אחר": "approach",
        "רץ (עם חפץ או בלי)": "run", "מתקרב לאדם אחר (עם חפץ או בלי)": "approach",
        "רץ עם חפץ": "run", "רץ בלי חפץ": "run",
        "מתקרב לאדם אחר עם חפץ": "approach", "מתקרב לאדם אחר בלי חפץ": "approach"}
OBJECT = {"סכין": "knife", "אקדח": "gun", "נשק": "gun", "תיק": "bag", "טלפון": "cell phone", "בקבוק": "bottle",
          "מספריים": "scissors", "מחבט": "baseball bat", "כוס": "cup", "מחשב נייד": "laptop",
          "מטרייה": "umbrella", "ספר": "book", "אש": "fire", "עשן": "smoke", "אש / עשן": "fire_or_smoke",
          "חפץ אחר": None}
HANDS = {"יד אחת": 1, "שתי ידיים": 2, "1": 1, "2": 2}
NEEDS_OBJECT = alert_rules.NEEDS_OBJECT
# The ignite rule alerts only on fire that appears where a person stood. A sentence that asks to be told
# when fire or smoke is SEEN, with no word about lighting it, would then miss a fire nobody lit: it is
# read as "a fire is in view".
FIRE_AS_OBJECT = True


def _short_keys(r):
    """headers may carry a note in brackets ("כמה ידיים (רק ל'מרים ידיים')"): key them by the words before it."""
    return {(k or "").split("(")[0].strip(): v for k, v in r.items()}


def _fire_class(text):
    """the sheet has one choice for fire and smoke: the class the sentence names."""
    t = alert_rules.tokenize(text)
    fire = alert_rules._any(t, alert_rules.OBJECT_WORDS["fire"])
    smoke = alert_rules._any(t, alert_rules.OBJECT_WORDS["smoke"])
    return "fire" if fire and not smoke else "smoke" if smoke and not fire else "fire_or_smoke"


def _people(value):
    try:
        return int(float((value or "").strip())) + 1
    except ValueError:
        return 1


def convert(rows):
    """rows: dicts keyed by the Sheet's headers -> (records, skipped reasons)."""
    out, skipped = [], []
    for i, r in enumerate(rows, start=2):
        r = _short_keys(r)
        text = " ".join((r.get("המשפט, במילים שלך") or "").split())
        meant = (r.get("מה התכוונת") or "").strip()
        if not text:
            continue
        if meant not in KIND:
            skipped.append((i, text, "no 'what you meant'" if not meant else f"unknown choice {meant!r}"))
            continue
        kind = KIND[meant]
        obj_he = (r.get("איזה חפץ") or "").strip().rstrip("\\ ")
        # an object typed in by hand ("חבילה", "בגדים שחורים") is one the system has no detector for: like "חפץ אחר"
        obj = OBJECT.get(obj_he, None) if obj_he else ""
        if kind == "ignite":
            if FIRE_AS_OBJECT and not alert_rules._any(alert_rules.tokenize(text), alert_rules.IGNITE_WORDS):
                kind, obj = "object", _fire_class(text)
        elif kind in NEEDS_OBJECT:
            if obj is None:                      # an object the system has no detector for: it should refuse
                kind, obj = "none", ""
            elif obj == "fire_or_smoke":
                obj = _fire_class(text)
            elif not obj and kind == "snatch":
                obj = "bag"
            elif not obj:
                skipped.append((i, text, "the action needs an object, none chosen"))
                continue
        if kind in alert_rules.OPTIONAL_OBJECT and obj is None:      # running with an object no detector knows
            kind, obj = "none", ""
        rec = {"text": text, "kind": kind,
               "object": (obj or "") if kind in NEEDS_OBJECT or kind in alert_rules.OPTIONAL_OBJECT else "",
               "hands": HANDS.get((r.get("כמה ידיים") or "").strip(), 2) if kind == "hands_up" else 0,
               "author": (r.get("מי כתב") or "").strip()}
        if kind == "person":
            rec["min_people"] = _people(r.get("כמה אנשים"))
        out.append(rec)
    return out, skipped


def load(path=SHEET):
    """the sheet's CSV -> (records, skipped reasons)."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        return convert(list(csv.DictReader(f)))


def split(recs):
    """-> (train, test), in the order of the sheet."""
    test = set()
    for kind in {r["kind"] for r in recs}:
        texts = sorted({r["text"] for r in recs if r["kind"] == kind}, key=lambda t: zlib.crc32(t.encode("utf-8")))
        test |= {t for i, t in enumerate(texts) if i % 5 in TEST_SLOTS}
    return [r for r in recs if r["text"] not in test], [r for r in recs if r["text"] in test]


def main():
    if len(sys.argv) > 2:
        sys.exit(__doc__)
    if len(sys.argv) == 2 and os.path.abspath(sys.argv[1]) != os.path.abspath(SHEET):
        shutil.copyfile(sys.argv[1], SHEET)
    recs, skipped = load()
    train, test = split(recs)
    for path, part in ((TRAIN, train), (OUT, test)):
        with open(path, "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        kinds = {}
        for r in part:
            kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        print(f"{os.path.basename(path)}: {len(part)} sentences  {kinds}")
    authors = {r["author"] for r in recs if r["author"]}
    print(f"{len(recs)} sentences from {len(authors)} people")
    for i, text, why in skipped:
        print(f"  skipped row {i}: {why}: {text}".encode("ascii", "backslashreplace").decode())


if __name__ == "__main__":
    main()
