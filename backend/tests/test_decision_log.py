"""The decision log: why a sentence became its rule, and why each rule fired or did not, frame by frame."""
import json
import os
import sys

import pytest

import alert_rules as ar
from tests.test_alert_rules import at, moving, person, knife

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "live"))


def test_every_rule_says_how_its_sentence_was_understood():
    r = ar.parse("מישהו רץ עם אקדח")
    assert r["rule"]["why"]["decided"].startswith("keywords")         # run: the keywords decide
    assert r["rule"]["why"]["keywords"] == {"kind": "run", "object": "gun", "hands": 0}
    r = ar.parse("מישהו מחזיק סכין")
    why = r["rule"]["why"]
    assert why["keywords"]["kind"] == "hold"
    if why["model"]:                                                    # a trained language model is in the repo
        assert 0 <= why["model"]["kind_p"] <= 1 and why["thresholds"]["sure"] > 0
    assert ar.parse("מה השעה")["why"]["decided"]                        # not understood: still says why


def test_trace_is_off_unless_asked():
    ev = ar.Evaluator()
    rule = ar.make_rule("x", "hold", "knife")
    ev.step([rule], [person(250)], knife(250), 0.0)
    assert ev.trace == {}


def test_hold_trace_names_each_building_block():
    ev = ar.Evaluator(trace=True)
    rule = ar.make_rule("x", "hold", "knife")
    ev.step([rule], [person(250)], knife(250), 0.0)
    checks = {c[0]: c for c in ev.trace[rule["id"]]["1"]}
    assert checks["knife seen (detector conf)"][1] == 0.5
    assert checks["left wrist seen (keypoint conf)"][3] is True
    assert any(name.startswith("left wrist on knife") and c[3] for name, c in checks.items())
    assert checks["rule"][3] is True
    ev = ar.Evaluator(trace=True)
    ev.step([rule], [person(250)], [], 0.0)                            # no knife: the failing check is named
    checks = {c[0]: c for c in ev.trace[rule["id"]]["1"]}
    assert checks["knife seen (detector conf)"][3] is False and checks["rule"][3] is False


def test_run_trace_gives_the_speed_and_its_threshold():
    ev, rule, t = ar.Evaluator(trace=True), ar.make_rule("x", "run", ""), 0.0
    for persons, objs in moving(2.0, seconds=1.6, dt=0.2):
        ev.step([rule], persons, objs, t)
        t += 0.2
    speed = ev.trace[rule["id"]]["1"][0]
    assert speed[0] == "speed (body heights / s)" and abs(speed[1] - 2.0) < 0.05 and speed[2] == f">= {ar.RUN_SPEED}"


def test_live_log_and_its_explanation(tmp_path, monkeypatch, capsys):
    pytest.importorskip("cv2")
    import live_engine
    import explain_log
    monkeypatch.setattr(live_engine, "LOG_DIR", str(tmp_path))
    monkeypatch.setattr(live_engine, "LOG", True)
    eng = live_engine.LiveEngine()
    eng.evaluator = ar.Evaluator(trace=True)
    run = eng.add_rule(ar.parse("מישהו רץ")["rule"])[0]
    hold = eng.add_rule(ar.parse("מישהו מחזיק סכין")["rule"])[0]
    t = 0.0
    for persons, objs in moving(2.0, seconds=3.0, dt=0.2):
        alerts, progress = eng.evaluator.step([run, hold], persons, objs, t)
        eng.frame_no += 1
        eng._log(eng.frame_record([run, hold], persons, objs, alerts, progress, t))
        t += 0.2
    eng.log_file.close()
    path = next(tmp_path.iterdir())
    lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
    assert [l["type"] for l in lines[:2]] == ["rule", "rule"] and lines[0]["why"]["decided"]
    assert any(l["type"] == "frame" and l["alerts"] for l in lines)
    explain_log.explain(str(path))
    out = capsys.readouterr().out
    assert "1 alert(s)" in out and "speed (body heights / s)" in out          # the run rule fired, with why
    assert "no alert" in out and "knife seen" in out                          # the knife rule did not, with why


def test_developer_mode_changes_a_threshold_and_puts_it_back():
    pytest.importorskip("cv2")
    from fastapi.testclient import TestClient
    import main
    c = TestClient(main.app)
    names = {s["name"]: s for s in c.get("/live/settings").json()["settings"]}
    assert names["run_speed"]["value"] == names["run_speed"]["default"] == ar.RUN_SPEED
    try:
        out = {s["name"]: s for s in c.post("/live/settings", json={"values": {"run_speed": 2.2}}).json()["settings"]}
        assert out["run_speed"]["value"] == 2.2 and ar.RUN_SPEED == 2.2         # the rules read it at once
        c.post("/live/settings", json={"values": {"run_speed": 99}})
        assert ar.RUN_SPEED == names["run_speed"]["max"]                        # kept inside its range
        assert c.post("/live/settings", json={"values": {"nope": 1}}).status_code == 400
    finally:
        c.post("/live/settings", json={"values": {"run_speed": None}})
    assert ar.RUN_SPEED == names["run_speed"]["default"]


def test_recorded_video_action_search_says_why(tmp_path, monkeypatch):
    """/events in developer mode: why each moment was found, and what failed when nothing was."""
    pytest.importorskip("cv2")
    from fastapi.testclient import TestClient
    import main
    import live_engine
    cache = tmp_path / "run.mp4.jsonl"
    models = live_engine.DET_MODELS + live_engine.EXTRA_MODELS + [live_engine.POSE_MODEL]
    lines = [json.dumps({"video": "run.mp4", "fps": main.EVENT_FPS, "duration": 3, "w": 640, "h": 480, "models": models})]
    t = 0.0
    for persons, objs in moving(2.0, seconds=3.0, dt=0.2):
        lines.append(json.dumps({"t": round(t, 3), "persons": persons, "objects": objs}))
        t += 0.2
    cache.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(main, "_perception_path", lambda video: str(cache))
    monkeypatch.setattr(main, "video_path", lambda video: str(tmp_path / video))   # analysed already: no file needed
    c = TestClient(main.app)
    out = c.post("/events", json={"video": "run.mp4", "text": "מישהו רץ"}).json()
    assert out["status"] == "ready" and out["total"] >= 1
    assert out["results"][0]["why"][0][0] == "speed (body heights / s)" and out["results"][0]["why"][0][3] is True
    assert out["why"]["rule"]["decided"] and out["why"]["checked"] > 0
    out = c.post("/events", json={"video": "run.mp4", "text": "מישהו מחזיק סכין"}).json()
    assert out["total"] == 0
    assert out["why"]["fails"][0][0] == "knife seen (detector conf)"        # nothing found: the detector saw no knife
    assert "log" not in out                                                   # the log only in developer mode
    out = c.post("/events", json={"video": "run.mp4", "text": "מישהו רץ", "dev": True}).json()
    assert len(out["log"]) == len(lines) - 1 and any(f["alert"] for f in out["log"])
    first = out["log"][0]
    assert first["persons"][0][0] == 1 and "checks" in first and "below" in first


def test_newest_live_log_can_be_downloaded(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from fastapi.testclient import TestClient
    import main
    import live_engine
    monkeypatch.setattr(live_engine, "LOG_DIR", str(tmp_path))
    c = TestClient(main.app)
    assert c.get("/live/log").status_code == 404
    (tmp_path / "live_a.jsonl").write_text('{"type": "rule"}\n', encoding="utf-8")
    r = c.get("/live/log")
    assert r.status_code == 200 and r.text.startswith('{"type": "rule"}') and "live_a.jsonl" in r.headers["content-disposition"]
