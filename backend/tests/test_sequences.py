"""Ordered requests, "X and then Y": reading them, and firing only when the steps happen in that order."""
import json

import pytest

import alert_rules as ar
from tests.test_alert_rules import at, obj, walker

DT = 0.2


def seq(text):
    rule = ar.parse(text)["rule"]
    assert rule and rule["kind"] == "sequence", text
    return rule


def kinds(text):
    return [(s["kind"], s["object"]) for s in seq(text)["steps"]]


def alerts_of(rule, frames, dt=DT, ev=None, t0=0.0):
    """[(time, alert)] over the frames."""
    ev, out = ev or ar.Evaluator(trace=True), []
    for i, (persons, objects) in enumerate(frames):
        t = t0 + dt * (i + 1)
        out += [(round(t, 2), a) for a in ev.step([rule], persons, objects, t)[0]]
    return out


# ------------------------------------------------ reading the sentence
def test_a_sentence_with_an_order_becomes_steps():
    want = [("approach", ""), ("raise_object", "knife")]
    for text in ("מישהו מתקרב לאדם אחר ואז מרים סכין", "תתריעי לי אם מישהו מתקרב לאדם אחר ואחר כך מרים סכין",
                 "מישהו מתקרב לאדם אחר, לאחר מכן הוא מרים סכין",
                 "someone comes up to another person and then raises a knife",
                 "someone comes up to another person, then he raises a knife"):
        assert kinds(text) == want, text
    assert kinds("מחזיק סכין ואז מרים אותה ואז בורח") == [("hold", "knife"), ("raise_object", "knife"), ("run", "")]
    assert ar.rule_objects(seq("מישהו מחזיק אקדח ואז מצית אש")) == {"gun", "fire", "smoke"}


def test_the_user_reads_the_order_and_the_terms():
    r = seq("מישהו מתקרב לאדם אחר ואז מרים סכין")
    assert r["label"] == "מישהו מתקרב לאדם אחר ואז מרים סכין"
    assert r["description"] == "אתריע לך כשמישהו מתקרב לאדם אחר ואז מרים סכין (אותו אדם, עד 10 שניות בין שלב לשלב)"
    assert "אותו אדם" not in seq("יש אש ואז יש עשן")["description"]


def test_the_time_between_steps_can_be_said():
    assert seq("מישהו מתקרב לאדם אחר ואז מרים סכין")["window"] == ar.SEQUENCE_WINDOW
    r = seq("מישהו מתקרב לאדם אחר ואז מרים סכין תוך 5 שניות")
    assert r["window"] == 5 and r["steps"][1]["duration"] == ar.DEFAULT_DURATION["raise_object"]
    assert seq("someone holds a gun and then runs within two minutes")["window"] == 120
    assert seq("מישהו מחזיק סכין 3 שניות ואז רץ")["steps"][0]["duration"] == 3


def test_what_to_do_is_not_a_step():
    for text in ("אם מישהו מרים סכין ואז תתריע לי", "if someone raises a knife then alert me"):
        out = ar.parse(text)
        assert out["rule"]["kind"] == "raise_object" and "partial" not in out, text


def test_a_step_that_cannot_be_seen_is_named_and_asked_about():
    out = ar.parse("מישהו מרים סכין ואז נופל")
    assert out["rule"]["kind"] == "raise_object" and out["partial"] == ["נופל"] and "להפעיל" in out["note"]
    out = ar.parse("מישהו מחזיק סכין ואז נופל ואז רץ")
    assert out["rule"]["kind"] == "sequence" and len(out["rule"]["steps"]) == 2 and out["partial"] == ["נופל"]
    assert ar.parse("מה השעה ואז כלום")["rule"] is None


def test_no_word_of_order_no_sequence():
    for text in ("מישהו רץ ומרים סכין", "מישהו מתקרב לאדם אחר", "מישהו מרים סכין", "more than 2 people"):
        assert ar.split_steps(text) == ([text], None)
        assert ar.parse(text)["rule"]["kind"] != "sequence"


# ------------------------------------------------ one after the other
def armed(x, pid=1, up=False):
    """a person at x with a knife in the left hand, held low or raised above the shoulder."""
    p, _ = at(x, pid=pid)
    y = 110 if up else 250
    p["kpts"][ar.L_WRIST] = [x - 30, y, 0.9]
    return p, [obj("knife", x - 30, y, size=20)]


def scene(walks, ups, n, walker_id=1, raiser=None):
    """person 1 walks up to person 2 (at x=900) while `walks`; the knife is raised in the frames of `ups`.
    raiser = 2: the knife is in the hand of the person who stands."""
    frames, x = [], 100.0
    for i in range(n):
        x += 60 if i in walks else 0
        if raiser == 2:
            a, (b, o) = at(x, pid=walker_id)[0], armed(900, 2, i in ups)
        else:
            (a, o), b = armed(x, walker_id, i in ups), at(900, pid=2)[0]
        frames.append(([a, b], o))
    return frames


RULE = "מישהו מתקרב לאדם אחר ואז מרים סכין"
WALK = range(5, 16)             # ends at x = 760, next to person 2


def test_fires_when_the_steps_happen_in_order():
    got = alerts_of(seq(RULE), scene(WALK, range(20, 30), 35))
    assert len(got) == 1
    t, a = got[0]
    assert a["person"] == 1 and a["kind"] == "sequence" and a["box"]
    assert t > DT * 21 + 0.35 and a["since"] < t               # not before the knife is up for its duration


def test_silent_when_only_one_step_or_the_wrong_order():
    r = seq(RULE)
    assert alerts_of(r, scene(WALK, [], 35)) == []                       # comes up, no knife raised
    assert alerts_of(r, scene([], range(20, 30), 35)) == []              # raises, never came up
    assert alerts_of(r, scene(range(15, 26), range(1, 8), 50)) == []     # raised it first, then came up
    assert alerts_of(r, scene(WALK, range(0, 35), 35)) == []             # came with the knife already up
    assert len(alerts_of(r, scene(WALK, [*range(0, 17), *range(24, 32)], 35))) == 1   # lowered, then raised again


def test_the_same_person_does_all_the_steps():
    assert alerts_of(seq(RULE), scene(WALK, range(20, 30), 35, raiser=2)) == []


def test_too_long_between_the_steps():
    late = scene(WALK, range(90, 100), 105)                              # ~14 s after coming up
    assert alerts_of(seq(RULE), late) == []
    assert len(alerts_of(seq(RULE + " תוך 20 שניות"), late)) == 1


def test_one_alert_for_one_raise():
    r = seq(RULE)
    assert len(alerts_of(r, scene(WALK, range(20, 60), 60))) == 1        # held up for 8 s: not again after the cooldown


def test_a_slow_computer_still_sees_the_order():
    frames = [f for i, f in enumerate(scene(WALK, range(20, 40), 45)) if i % 5 == 0]     # one frame a second
    assert len(alerts_of(seq(RULE), frames, dt=1.0)) == 1


def test_hold_and_then_run():
    r = seq("מישהו מחזיק סכין ואז רץ")
    stand = [([armed(100)[0]], armed(100)[1])] * 12
    away = [([at(100 + 160 * i)[0]], []) for i in range(1, 10)]          # 2.5 heights a second
    assert len(alerts_of(r, stand + away)) == 1
    assert alerts_of(r, [([at(100)[0]], [])] * 12 + away) == []           # runs, never held a knife


def test_fire_and_then_run_is_about_who_lit_it():
    r = seq("מישהו מצית אש ואז רץ")
    fire = [obj("fire", 190, 380)]
    stand = [([walker(1, 100), walker(2, 1500)], [])] * 25 + [([walker(1, 100), walker(2, 1500)], fire)] * 5
    runs = lambda who: [([walker(1, 100 + (160 * i if who == 1 else 0)), walker(2, 1500 + (160 * i if who == 2 else 0))],
                         fire) for i in range(1, 9)]
    assert [a["person"] for _, a in alerts_of(r, stand + runs(1))] == [1]
    assert alerts_of(r, stand + runs(2)) == []


def test_and_then_someone_else_comes_in():
    r = seq("מישהו מרים יד ואז נכנס עוד אדם")
    up = walker(1, 100, wrist=(170, 100))
    raised = [([up], [])] * 10
    assert alerts_of(r, raised + [([walker(1, 100)], [])] * 20) == []     # the one who was there does not count
    assert len(alerts_of(r, raised + [([walker(1, 100), walker(2, 500)], [])] * 10)) == 1


def test_progress_follows_the_steps():
    r, ev, seen = seq(RULE), ar.Evaluator(), []
    for i, (persons, objects) in enumerate(scene(WALK, range(20, 30), 24)):
        seen.append(ev.step([r], persons, objects, DT * (i + 1))[1][r["id"]])
    assert seen[3] == 0 and seen[18] == 0.5 and seen[-1] == 1.0


def test_a_single_rule_next_to_a_sequence_is_not_changed():
    single, r = ar.parse("מישהו מרים סכין")["rule"], seq(RULE)
    frames = scene([], range(5, 12), 20)
    alone = [t for t, _ in alerts_of(single, frames)]
    ev, both = ar.Evaluator(), []
    for i, (persons, objects) in enumerate(frames):
        both += [round(DT * (i + 1), 2) for a in ev.step([r, single], persons, objects, DT * (i + 1))[0] if a["rule"] == single["id"]]
    assert alone == both and len(alone) == 1


# ------------------------------------------------ the server
def test_trace_says_which_step_a_person_is_at():
    r, ev = seq(RULE), ar.Evaluator(trace=True)
    for i, (persons, objects) in enumerate(scene(WALK, [], 20)):
        ev.step([r], persons, objects, DT * (i + 1))
    names = {c[0]: c[3] for c in ev.trace[r["id"]]["1"]}
    assert names["step 1 done"] is True and names["step 2 done"] is False
    assert names["step 2: left wrist above shoulder"] is False
    assert {c[0]: c[3] for c in ev.trace[r["id"]]["2"]}["step 1 done"] is False
    assert set(ev.trace) == {r["id"]}
    json.dumps(ev.trace)                                                  # goes to the browser and the log


def test_live_rules_and_log(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "live"))
    import explain_log
    import live_engine
    monkeypatch.setattr(live_engine, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(live_engine, "LOG", True)
    eng = live_engine.LiveEngine()
    eng.evaluator = ar.Evaluator(trace=True)
    r, new = eng.add_rule(seq(RULE))
    assert new and eng.add_rule(seq(RULE)) == (r, False)                          # the same request again
    assert eng.add_rule(seq("מישהו מתקרב לאדם אחר ואז מרים אקדח"))[1]           # another step: another alert
    assert eng.add_rule(seq("מישהו מרים סכין ואז מתקרב לאדם אחר"))[1]           # another order: another alert
    for i, (persons, objects) in enumerate(scene(WALK, range(20, 30), 35)):
        t = DT * (i + 1)
        alerts, progress = eng.evaluator.step([r], persons, objects, t)
        eng._log(eng.frame_record([r], persons, objects, alerts, progress, t))
    eng.log_file.close()
    explain_log.explain(str(next(tmp_path.iterdir())), only_rule=r["id"])
    out = capsys.readouterr().out
    assert "step 2: מישהו מרים סכין" in out and "1 alert(s)" in out and "✓ step 2 done" in out
