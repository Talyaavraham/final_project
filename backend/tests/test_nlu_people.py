"""The sentences people wrote (nlu/data/people_sheet.csv): how the sheet is read,
the train / test split, and the parsing fixes those sentences asked for."""
import json
import os

import pytest

import alert_rules as ar
from nlu import import_people as people

DATA = os.path.join(os.path.dirname(os.path.abspath(people.__file__)), "data")


def texts(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        return {json.loads(l)["text"] for l in f if l.strip()}


def test_sheet_is_read_into_rules():
    rows, skipped = people.load()
    by_text = {r["text"]: r for r in rows}
    r = by_text["תודיע לי אם יש 4 אנשים ומעלה"]              # the sheet says 3: "more than 3" -> from 4
    assert (r["kind"], r["min_people"]) == ("person", 4)
    r = by_text["תחפש אש"]                                    # asks to see fire, not that someone lights it
    assert (r["kind"], r["object"]) == ("object", "fire")
    r = by_text["Let me know if someone grabs a bag and runs"]
    assert (r["kind"], r["object"]) == ("snatch", "bag")
    assert by_text["מישהו לוקח חבילה מהדלת"]["kind"] == "none"            # no detector knows a package: refuse
    assert len(rows) == 25 and not skipped


def test_no_test_sentence_is_trained_on():
    train, test = people.split(people.load()[0])
    assert train and test and not {r["text"] for r in train} & {r["text"] for r in test}
    assert texts("people_train.jsonl") == {r["text"] for r in train}       # the files on disk are this split
    assert texts("test_people.jsonl") == {r["text"] for r in test}
    tested = texts("test_people.jsonl") | texts("test_handwritten.jsonl") | texts("test_templates.jsonl")
    assert not tested & (texts("train_people_style.jsonl") | texts("people_train.jsonl"))
    assert not (texts("test_people.jsonl") | texts("test_templates.jsonl")) & texts("train.jsonl")
    # known since 2026-11-24: two of the 68 handwritten test sentences are also template sentences
    assert texts("test_handwritten.jsonl") & texts("train.jsonl") == {"more than three people", "thank you"}


@pytest.mark.parametrize("text,n", [
    ("תודיע לי אם יש 4 אנשים ומעלה", 4),                       # "ומעלה" is not "מעל"
    ("אם נכנסים אנשים ויש כבר מעל 4 בחדר תעדכן אותי", 5),      # the number is not next to "אנשים"
    ("תן לי התראה אם יש תשעה אנשים או יותר", 9),
    ("אם יש מעל חמישה אנשים תודיע לי", 6),
    ("אם יש יותר מ10 איש במצלמה", 11),
    ("there are 3 people or more", 3),
    ("more than 2 people", 3),
    ("someone holds a knife for more than 3 seconds", None),   # seconds, not people
    ("מישהו בחדר יותר מ5 שניות", None),
])
def test_number_of_people(text, n):
    assert ar.parse_people(text) == n


def test_weapon_in_hand_is_an_alert_whatever_else_they_do():
    # 2026-11-29: running and coming up to someone are rules of their own now (run / approach)
    r = ar.parse_rules("משהו רץ עם אקדח בידיים")               # "משהו" = how people type "מישהו"
    assert (r["kind"], r["object"]) == ("run", "gun")
    r = ar.parse_rules("משהו מתקרב עם סכין לגב של משהו אחר")
    assert (r["kind"], r["object"]) == ("approach", "knife")
    assert ar.parse_rules("מישהו רץ")["kind"] == "run"
    assert ar.parse_rules("מישהו צועק עם אקדח")["kind"] == "hold"   # a weapon in hand, whatever else they do


def test_seeing_people_is_a_person_rule():
    r = ar.parse_rules("אם אתה רואה אנשים חשודים - לבושים שחור או עם כיסוי פנים תעדכן")
    assert (r["kind"], r["min_people"]) == ("person", 1)
    assert ar.parse_rules("מה אתה רואה") is None


def test_every_sentence_of_the_sheet_becomes_its_rule():
    if ar.nlu_info()["model"] is False:
        pytest.skip("no trained model (nlu/model.npz)")
    for r in people.load()[0]:
        rule = ar.parse(r["text"])["rule"]
        if r["kind"] == "none":
            assert rule is None, r["text"]
            continue
        assert rule is not None, r["text"]
        assert rule["kind"] == r["kind"], r["text"]
        if r["kind"] in ar.NEEDS_OBJECT:
            assert rule["object"] == r["object"], r["text"]
        if r["kind"] == "person":
            assert rule["min_people"] == r["min_people"], r["text"]


def test_the_model_does_not_invent_an_object():
    if ar.nlu_info()["model"] is False:
        pytest.skip("no trained model (nlu/model.npz)")
    for text in ("מישהו מחזיק פטיש", "someone holds a hammer", "מישהו לוקח חבילה מהדלת"):
        out = ar.parse(text)
        assert out["rule"] is None, text                        # was: "holds a bag" / "holds a bat"
    assert ar.parse("תחפש נשקים")["rule"]["object"] == "gun"


def test_no_model_learns_the_kinds_the_keywords_decide():
    """run / approach are keyword-only: if a model file knew them and the e5 file did not, the server would
    silently drop the e5 model (nlu/model.py checks that both know the same kinds)."""
    import numpy as np
    from nlu import train
    assert train.KEYWORDS_ONLY == ar.OPTIONAL_OBJECT
    for name in ("model.npz", "model_e5.npz"):
        path = os.path.join(os.path.dirname(__file__), "..", "nlu", name)
        if os.path.isfile(path):
            kinds = {str(k) for k in np.load(path)["kind_labels"]}
            assert not kinds & ar.OPTIONAL_OBJECT, name
