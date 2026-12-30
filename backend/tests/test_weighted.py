"""live/weighted.py: the graded conditions, the weights, and the comparison with the hard rules (synthetic videos)."""
import json
import os
import subprocess
import sys

import pytest
from test_learned import BACKEND, make, person

sys.path.insert(0, os.path.join(BACKEND, "live"))
import weighted as W  # noqa: E402

GUN = {"cls": "gun", "conf": 0.5, "box": [170, 125, 190, 150]}


def last(frames):
    """conditions of the best candidate of the last frame, by name (equal weights)"""
    _, cands = W.video_conditions(frames, "gun")
    return dict(zip(W.CONDITIONS, max(cands[-1], key=lambda c: W.score_of(c, [0.2] * 5))))


def clip(persons, objects, n=6):
    return [{"t": i / 3, "persons": persons, "objects": objects} for i in range(n)]


def test_a_raised_gun_scores_high_on_every_condition():
    c = last(clip([person(200, wrist_y=140)], [GUN]))
    assert c == pytest.approx({"object": 0.5, "hand": 1, "raise": 1, "together": 1, "time": 1})


def test_the_conditions_are_graded_not_yes_or_no():
    just_below = last(clip([person(200, wrist_y=160)], [dict(GUN, box=[170, 145, 190, 170])]))
    assert 0.8 < just_below["raise"] < 1              # 10 px under the shoulder: the hard rule says no
    beside = last(clip([person(200, wrist_y=140)], [dict(GUN, box=[90, 125, 140, 150])]))
    assert 0 < beside["hand"] < 1


def test_one_person_must_have_all_the_conditions():
    """one holds a gun low, another raises an empty hand"""
    low = {"cls": "gun", "conf": 0.5, "box": [170, 330, 190, 350]}
    c = last(clip([person(200, wrist_y=340), person(500, wrist_y=100, pid=2)], [low]))
    assert c["hand"] == 1 and c["raise"] == 0


def test_an_object_without_a_person_still_counts_and_one_frame_is_weak():
    c = last(clip([], [GUN]))
    assert c["object"] == pytest.approx(0.5) and c["hand"] == c["time"] == 0
    flash = clip([person(200, wrist_y=140)], [], n=5) + [dict(clip([person(200, wrist_y=140)], [GUN], 1)[0], t=5 / 3)]
    assert last(flash)["time"] < 0.2 and last(flash)["object"] < 0.1


def test_pick_stays_within_the_budget():
    m = lambda r, f: {"recall": r, "false_per_hour": f, "caught": 1}
    curve = {0.3: m(0.9, 50), 0.5: m(0.6, 10), 0.7: m(0.6, 4), 0.9: m(0.2, 0)}
    assert W.pick(curve, 20) == 0.7 and W.pick(curve, 100) == 0.3 and W.pick(curve, 1) == 0.9
    assert W.pick({0.3: m(0.9, 50)}, 10) is None


def test_train_then_compare(tmp_path):
    pytest.importorskip("scipy")
    tr_gt, tr_p = make(tmp_path, {f"tr{i}.mp4": [[10 + i, 14 + i], [40, 43]] for i in range(5)})
    d = tmp_path / "test"; d.mkdir()
    te_gt, te_p = make(d, {f"te{i}.mp4": [[20 + i, 24 + i]] for i in range(3)})
    model, name = str(tmp_path / "m.json"), str(tmp_path / "res")

    def run(*a):
        r = subprocess.run([sys.executable, "live/weighted.py", *a], capture_output=True, text=True, cwd=BACKEND)
        assert r.returncode == 0, r.stderr
        return r.stdout
    run("train", "--gt", tr_gt, "--perception", tr_p, "--scenario", "weapon", "--out", model)
    w = json.load(open(model))["weights"]
    assert sum(w.values()) == pytest.approx(1, abs=1e-3) and min(w.values()) >= 0
    assert w["object"] < 0.5                           # the gun on the table is seen as well as the one in the hand
    out = run("compare", "--train-gt", tr_gt, "--train-perception", tr_p, "--gt", te_gt, "--perception", te_p,
              "--model", model, "--name", name)
    res = json.load(open(name + ".json"))["scenarios"]["weapon"]
    s = res["score, learned weights (budget 5)"]
    assert s["caught"] == 3 and s["false"] == 0, out
    assert "object only (budget 5)" not in res          # it cannot tell the table from the hand: too many false alarms
    # a video that is in both sets must stop the comparison
    r = subprocess.run([sys.executable, "live/weighted.py", "compare", "--train-gt", tr_gt, "--train-perception", tr_p,
                        "--gt", tr_gt, "--perception", tr_p, "--model", model, "--name", name],
                       capture_output=True, text=True, cwd=BACKEND)
    assert r.returncode != 0 and "both in training" in r.stderr
