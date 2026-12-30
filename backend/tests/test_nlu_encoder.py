"""The sentence encoder that knows meaning (nlu "e5", 2026-11-29): which model file the server
loads, and the rules that keep a surer model from making up alerts."""
import numpy as np
import pytest

import alert_rules as ar
from nlu import features, model


class Says:
    """a model with a fixed answer."""

    def __init__(self, encoder="e5", **answer):
        self.encoder_name = encoder
        self.answer = {"kind": "none", "kind_p": 0.9, "object": "bag", "object_p": 0.2, "hands": 0, "hands_p": 1.0,
                       **answer}

    def predict(self, text):
        return dict(self.answer)


def understand(monkeypatch, text, **answer):
    m = Says(**answer)
    monkeypatch.setattr(ar, "_nlu", lambda: m)
    return ar.understand(text)


def test_each_encoder_has_its_thresholds():
    assert ar.thresholds("hash") == (ar.MODEL_SURE, ar.MODEL_OVERRIDE, ar.MODEL_SURE)
    assert ar.thresholds("e5") == (ar.SENTENCE_SURE, ar.SENTENCE_OVERRIDE, ar.SENTENCE_OBJECT)
    assert ar.SENTENCE_OVERRIDE < ar.MODEL_OVERRIDE          # the encoder that knows meaning decides sooner


def test_sentence_model_decides_from_04(monkeypatch):
    text = "מישהו מגביה סכין"                                 # keywords do not know "מגביה": "a knife in view"
    assert ar.parse_rules(text)["kind"] == "object"
    u = understand(monkeypatch, text, kind="raise_object", kind_p=0.45, object="knife", object_p=0.9)
    assert (u["kind"], u["object"]) == ("raise_object", "knife")
    u = understand(monkeypatch, text, encoder="hash", kind="raise_object", kind_p=0.45, object="knife", object_p=0.9)
    assert u["kind"] == "object"                              # the letters model overrides only from 0.8


def test_snatch_seen_only_by_the_model_needs_an_object(monkeypatch):
    text = "תחפשי חטיפה של ילד"                               # a kidnapping, not a bag
    assert ar.parse_rules(text) is None
    u = understand(monkeypatch, text, kind="snatch", kind_p=0.9, object="baseball bat", object_p=0.2)
    assert u["kind"] == "none" and u["missing"] == "object"   # was: "someone snatches a bag"
    u = understand(monkeypatch, text, kind="snatch", kind_p=0.9, object="bag", object_p=0.9)
    assert (u["kind"], u["object"]) == ("snatch", "bag")


def test_object_the_model_is_not_sure_of_is_not_used(monkeypatch):
    u = understand(monkeypatch, "someone holds a hammer", kind="hold", kind_p=0.85, object="knife", object_p=0.56)
    assert u["kind"] == "none" and u["missing"] == "object"   # 0.56 is above SENTENCE_SURE, below SENTENCE_OBJECT


def test_model_saying_nothing_keeps_the_partial_rule(monkeypatch):
    text = "שני אנשים הולכים מכות"
    u = understand(monkeypatch, text, kind="none", kind_p=0.95)
    assert u["kind"] == "person"                              # parse() then asks before running it
    # not "תתריע אם יש אקדח": since 2026-12-30 that is a short request and never reaches the model
    u = understand(monkeypatch, "תתריע אם יש אקדח על השולחן", kind="none", kind_p=0.95)
    assert u["kind"] == "none"                                # no left-out words: the model decides


def test_server_falls_back_to_the_letters_model(tmp_path, monkeypatch):
    """a computer where the e5 encoder was not downloaded still gets a model."""
    e5 = tmp_path / "model_e5.npz"
    np.savez(e5, encoder=np.array("e5"), n_train=np.array(1))
    monkeypatch.setattr(features, "local_folder", lambda name: None)
    monkeypatch.setattr(model, "MODELS", [str(e5), model.MODELS[-1]])
    monkeypatch.setattr(model, "_cache", {})
    m = model.load(None)
    assert m is not None and m.encoder_name == "hash"
    with pytest.raises(FileNotFoundError):
        model.NluModel(str(e5))


def test_model_that_misses_a_new_kind_is_not_used(tmp_path, monkeypatch):
    """a kind of rule was added and only the letters model was retrained: the older e5 file must not answer."""
    old, new = tmp_path / "model_e5.npz", tmp_path / "model.npz"
    np.savez(old, encoder=np.array("hash"), kind_labels=np.array(["hold", "none"]))
    np.savez(new, encoder=np.array("hash"), kind_labels=np.array(["hold", "none", "run"]))
    monkeypatch.setattr(model, "MODELS", [str(old), str(new)])
    monkeypatch.setattr(model, "_cache", {})
    assert model._kinds(str(new)) - model._kinds(str(old)) == {"run"}
    assert model.load(None).path == str(new)


def test_e5_understands_words_it_was_not_trained_on():
    m = model.load()
    if m is None or m.encoder_name != "e5":
        pytest.skip("the e5 encoder is not downloaded (python nlu/features.py e5)")
    for text, kind, obj in [("מישהו מגביה סכין", "raise_object", "knife"),       # the letters model: "a knife in view"
                            ("let me know if somebody brandishes a knife", "raise_object", "knife"),
                            ("תחפשי חטיפה של ילד", None, None),
                            ("someone holds a hammer", None, None)]:
        rule = ar.parse(text)["rule"]
        if kind is None:
            assert rule is None, text
        else:
            assert rule is not None and (rule["kind"], rule["object"]) == (kind, obj), text
