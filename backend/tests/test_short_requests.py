"""Short requests in the live chat (2026-12-30): only what to look for, "אישה" / "תחפש מכונית"."""
import pytest

import alert_rules as ar


class SaysNone:
    """a language model that is sure there is nothing to alert on (what e5 did with "אישה")"""
    encoder_name = "e5"

    def predict(self, text):
        return {"kind": "none", "kind_p": 0.99, "object": "bag", "object_p": 0.2, "hands": 0, "hands_p": 1.0}


@pytest.fixture(autouse=True)
def model_says_none(monkeypatch):
    monkeypatch.setattr(ar, "_nlu", lambda: SaysNone())


@pytest.mark.parametrize("text", ["אישה", "איש", "תחפש איש", "תחפשי אישה", "גבר", "ילד", "תמצא אדם", "בן אדם",
                                  "כשיש אישה בחדר", "woman", "find a man"])
def test_a_person_alone(text):
    rule = ar.parse(text)["rule"]
    assert (rule["kind"], rule["min_people"]) == ("person", 1)


@pytest.mark.parametrize("text, obj", [
    ("מכונית", "car"), ("תחפש מכונית", "car"), ("תתריע אם מכונית נכנסת", "car"), ("המכונית", "car"), ("cars", "car"),
    ("כיסא", "chair"), ("אופניים", "bicycle"), ("שולחן", "dining table"), ("סוס", "horse"), ("שעון", "clock"),
    ("שלט", "remote"), ("סכין", "knife"), ("תחפש טלפון", "cell phone"), ("מחשב", "laptop"), ("כוס יין", "wine glass"),
])
def test_an_object_alone(text, obj):
    rule = ar.parse(text)["rule"]
    assert (rule["kind"], rule["object"]) == ("object", obj)


def test_number_of_men_or_children():
    assert ar.parse("שני גברים")["rule"]["min_people"] == 2
    assert ar.parse_people("יותר מ3 ילדים") == 4
    assert ar.parse_people("3 women") == 3


@pytest.mark.parametrize("text", ["מישהו יושב על כיסא", "אין אישה", "לא איש", "מכונית מתקרבת", "אישה עם חולצה אדומה",
                                  "מישהו נופל", "פטיש", "לבן", "יש", "תחפש"])
def test_anything_more_is_not_a_short_request(text):
    assert ar.short_request(text) is None
    assert ar.parse(text)["rule"] is None


def test_an_object_the_running_detectors_do_not_know():
    assert ar.short_request("מכונית", classes=["person", "knife"]) is None


def test_every_detector_class_has_a_hebrew_word():
    named = {c for d in (ar.OBJECT_WORDS, ar.SHORT_OBJECT_WORDS) for c, ws in d.items() if any(map(ar.is_hebrew, ws))}
    assert set(ar.DEFAULT_CLASSES) - {"person"} <= named


def test_says_it_cannot_tell_a_woman_from_a_man():
    assert "כל אדם" in ar.parse("אישה")["rule"]["description"]
    assert "כל אדם" not in ar.parse("יש אנשים בחדר")["rule"]["description"]


def test_a_refusal_names_the_word():
    assert '"נופל"' in ar.parse("מישהו נופל")["reason"]
    assert '"פטיש"' in ar.parse("פטיש")["reason"]
    assert "רק כשאדם" in ar.parse("מכונית מתקרבת")["reason"]
