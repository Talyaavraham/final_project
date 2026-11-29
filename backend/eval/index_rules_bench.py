"""
Do the rules that turn detections into the index lose events? The extra
detectors (fire / smoke / gun / knife) are run once over the ground-truth
videos, on exactly the frames the indexer samples, and everything they see
(down to conf 0.1) is cached. The event segments of the index are then built
from that cache by several rule sets, in seconds, and scored:

    old              what the index held until 2026-11-26: model.track() per detector, one segment per
                     track id (the tracker is replayed on the cache: ultralytics' BYTETracker and the
                     rule of trackers/track.py that hides a new track until it is matched again)
    tracker+stitch   the tracker's output, joined by time and place (search.STITCH_EVENTS)
    stitch           every detection (model.predict, no tracker), joined by time and place
    new              stitch + the content rules: no gun / knife box bigger than search.EVENT_MAX_SIZE,
                     a fire / smoke event needs one detection of search.EVENT_PEAK (what the indexer does)

    python eval/index_rules_bench.py eval/ground_truth_heldout.json C:/path/Anomaly-Videos-Part-1 --db eval/heldout.db
    python eval/index_rules_bench.py eval/ground_truth_uca.json eval/data/ucf --db eval/benchmark_v2.db
    python eval/index_rules_bench.py ... --conf 0.2,0.3,0.4        # other EXTRA_CONF values, from the same cache
    python eval/index_rules_bench.py ... --check 3                 # replayed tracker against the real model.track()

Scores, hit scoring as everywhere else:
  detector alone   the event segments themselves (gun = weapon, knife, fire + smoke = fire)
  search           every ground-truth query through search.run_query (eval/offline_eval.py) on the index
                   of --db with its event segments replaced by the rule set's
The cache is eval/data/index_rules_<gt>.json; an interrupted run continues from it.
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import indexer                               # noqa: E402
import search                                # noqa: E402
from evaluate import prf, score              # noqa: E402
from query_parser import EVENT_CLASSES       # noqa: E402

KEEP_CONF = 0.1
SCENARIO = {"gun": "weapon", "knife": "knife", "fire": "fire", "smoke": "fire"}
RULES = ("old", "tracker+stitch", "stitch", "new")


def specs():
    """[(model file, {classes kept} or None)] of indexer.EXTRA_MODELS."""
    out = []
    for n in indexer.EXTRA_MODELS:
        name, _, only = n.partition("=")
        out.append((name.strip(), {c.strip().lower() for c in only.split("+") if c.strip()} or None))
    return out


def sampled(path):
    """(t, frame) of the frames the indexer gives to the extra detectors."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, int(round(fps / indexer.SAMPLE_FPS)))
    every = max(1, int(round(indexer.SAMPLE_FPS / indexer.EXTRA_FPS))) if indexer.EXTRA_FPS > 0 else 1
    i = n = 0
    while cap.grab():
        if i % step == 0:
            if n % every == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield i / fps, frame
            n += 1
        i += 1
    cap.release()
    yield i / fps, None                       # the duration


def scan(path, models):
    """{"w", "h", "duration", "times", "dets": {model: [[t, cls, conf, x1, y1, x2, y2], ...]}} of one video."""
    out = {"w": 0, "h": 0, "duration": 0.0, "times": [], "dets": {name: [] for name, _ in models}}
    for t, frame in sampled(path):
        if frame is None:
            out["duration"] = round(t, 2)
            break
        out["h"], out["w"] = frame.shape[:2]
        out["times"].append(round(t, 3))
        for name, m in models:
            res = m.predict(frame, verbose=False, conf=KEEP_CONF, imgsz=indexer.IMGSZ)[0]
            for b in res.boxes or []:
                out["dets"][name].append([round(t, 3), indexer.class_name(m, int(b.cls[0])), round(float(b.conf[0]), 3)]
                                         + [round(float(c), 1) for c in b.xyxy[0]])
    return out


# ------------------------------------------------------------------ rules
def row(t, tid, cls, conf, box, W, H):
    x1, y1, x2, y2 = box
    return (t, tid, cls, conf, 100 * x1 / W, 100 * y1 / H, 100 * (x2 - x1) / W, 100 * (y2 - y1) / H, "")


def plain_rows(v, conf):
    """Every detection >= conf of the classes each detector is kept for; no tracker, so no track ids."""
    rows, tid = [], -1
    for name, only in specs():
        for t, cls, c, *box in v["dets"].get(name, []):
            if c >= conf and (only is None or cls in only):
                rows.append(row(t, tid, cls, c, box, v["w"], v["h"]))
                tid -= 1
    return rows


def tracker_rows(v, conf):
    """
    What model.track(conf=conf, persist=True) gave the indexer, frame by frame: the boxes with a track id;
    in a frame with no track at all the raw detections (no id) unless a new track is waiting to be confirmed.
    """
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml
    cfg = IterableSimpleNamespace(**YAML.load(check_yaml(indexer.TRACKER)))
    rows, untracked = [], -1
    for k, (name, only) in enumerate(specs()):
        tracker = TRACKER_MAP[cfg.tracker_type](args=cfg)
        by_t = defaultdict(list)
        for t, cls, c, *box in v["dets"].get(name, []):
            if c >= conf:
                by_t[t].append((cls, c, box))
        names = sorted({cls for dets in by_t.values() for cls, _, _ in dets})
        for t in v["times"]:
            dets = by_t.get(t, [])
            arr = np.array([box + [c, names.index(cls)] for cls, c, box in dets], dtype=np.float32).reshape(-1, 6)
            tracks = tracker.update(Boxes(arr, (v["h"], v["w"])), None)
            if len(tracks) == 0:
                if any(not s.is_activated for s in tracker.tracked_stracks):
                    continue
                found = [(untracked - i, cls, c, box) for i, (cls, c, box) in enumerate(dets)]
                untracked -= len(dets)
            else:
                found = [(int(r[4]) + indexer.EXTRA_ID_BASE * (k + 1), names[int(r[6])], float(r[5]), list(r[:4]))
                         for r in tracks]
            rows += [row(t, tid, cls, c, box, v["w"], v["h"]) for tid, cls, c, box in found
                     if only is None or cls in only]
    return rows


def event_segments(v, rule, conf):
    rows = plain_rows(v, conf) if rule in ("stitch", "new") else tracker_rows(v, conf)
    keep = search.STITCH_EVENTS, search.EVENT_MAX_SIZE, search.EVENT_PEAK
    search.STITCH_EVENTS = 0 if rule == "old" else 1
    if rule != "new":
        search.EVENT_MAX_SIZE, search.EVENT_PEAK = {}, {}
    try:
        segs = search.track_segments(rows, v["duration"], v["w"] or 16, v["h"] or 9)
    finally:
        search.STITCH_EVENTS, search.EVENT_MAX_SIZE, search.EVENT_PEAK = keep
    for s in segs:
        s["embedding_vec"] = None
    return [s for s in segs if s["cls"] in EVENT_CLASSES], len(rows)


# ---------------------------------------------------------------- scoring
def line(name, c):
    p, r, f = prf(*c)
    return f"  {name:8s} P={p:.2f} R={r:.2f} F1={f:.3f}  (found {c[0]} of {c[0] + c[2]} windows, {c[0] + c[1]} segments returned)"


def detector_alone(gt, events):
    agg = defaultdict(lambda: [0, 0, 0])
    for video, spec in gt["videos"].items():
        if video not in events:
            continue
        for q in spec["queries"]:
            sc = q.get("scenario")
            if sc not in set(SCENARIO.values()):
                continue
            segs = [s for s in events[video] if SCENARIO.get(s["cls"]) == sc]
            for k, n in enumerate(score(segs, q["expected"], 0.3, "hit")):
                agg[sc][k] += n
    return agg


def through_search(gt, events, db_path):
    import offline_eval
    conn = sqlite3.connect(db_path)
    agg = defaultdict(lambda: [0, 0, 0])
    for video, q, res in offline_eval.answers(conn, gt, only=set(events), events=events):
        if q is None:
            continue
        for k, n in enumerate(score(res, q["expected"], 0.3, "hit")):
            agg[q.get("scenario") or "all"][k] += n
            agg["OVERALL"][k] += n
    conn.close()
    return agg


def check(cache, paths, n):
    """The replayed tracker against the real model.track() on the n videos with the most detections."""
    models = {name: indexer.load_model(name) for name, _ in specs()}
    busiest = sorted(cache, key=lambda v: -sum(len(d) for d in cache[v]["dets"].values()))[:n]
    for video in busiest:
        real = Counter()
        for name, only in specs():
            m = models[name]
            indexer.reset_tracker(m)
            for t, frame in sampled(paths[video]):
                if frame is None:
                    break
                res = m.track(frame, persist=True, verbose=False, conf=indexer.EXTRA_CONF,
                              tracker=indexer.TRACKER, imgsz=indexer.IMGSZ)[0]
                for b in res.boxes or []:
                    cls = indexer.class_name(m, int(b.cls[0]))
                    if only is None or cls in only:
                        real[(cls, "id" if b.id is not None else "no id")] += 1
        replay = Counter((r[2], "id" if r[1] >= 0 else "no id") for r in tracker_rows(cache[video], indexer.EXTRA_CONF))
        print(f"{video}: real model.track() {dict(sorted(real.items()))} | replayed {dict(sorted(replay.items()))}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gt")
    ap.add_argument("folder", help="the videos (sub-folders included)")
    ap.add_argument("--db", help="index of the same videos: also score the whole search with each rule set's event segments")
    ap.add_argument("--conf", default=str(indexer.EXTRA_CONF), help="EXTRA_CONF values to try, comma-separated")
    ap.add_argument("--cache", help="default: eval/data/index_rules_<gt>.json")
    ap.add_argument("--check", type=int, default=0, metavar="N",
                    help="compare the replayed tracker with the real model.track() on N videos, and stop")
    args = ap.parse_args()
    gt = json.load(open(args.gt, encoding="utf-8"))
    here = os.path.dirname(os.path.abspath(__file__))
    cache_path = args.cache or os.path.join(here, "data", "index_rules_" + os.path.splitext(os.path.basename(args.gt))[0] + ".json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    paths = {os.path.basename(f): f for f in glob.glob(os.path.join(args.folder, "**", "*.mp4"), recursive=True)}
    todo = [v for v in gt["videos"] if v not in cache and v in paths]
    print(f"detectors: {indexer.EXTRA_MODELS}, {indexer.EXTRA_FPS:g} frame/s, imgsz {indexer.IMGSZ}; "
          f"{len(todo)} videos to scan ({len(cache)} in {cache_path})", flush=True)
    if todo:
        models = [(name, indexer.load_model(name)) for name, _ in specs()]
        t0 = time.time()
        for n, v in enumerate(todo, 1):
            cache[v] = scan(paths[v], models)
            if n % 5 == 0 or n == len(todo):
                json.dump(cache, open(cache_path, "w"))
            print(f"[{n}/{len(todo)}] {v}: {sum(len(d) for d in cache[v]['dets'].values())} detections "
                  f"in {len(cache[v]['times'])} frames ({(time.time() - t0) / 60:.1f} min)", flush=True)
    if args.check:
        return check(cache, paths, args.check)

    cache = {v: c for v, c in cache.items() if v in gt["videos"]}
    hours = sum(c["duration"] for c in cache.values()) / 3600
    print(f"{len(cache)} videos, {hours:.1f} hours")
    for conf in (float(c) for c in args.conf.split(",")):
        for rule in RULES:
            events, n_rows, kept = {}, Counter(), Counter()
            for video, v in cache.items():
                events[video], n = event_segments(v, rule, conf)
                n_rows[rule] += n
                for s in events[video]:
                    kept[s["cls"]] += len(s["path"])
            total = sum(1 for v in cache.values() for name, only in specs() for d in v["dets"].get(name, [])
                        if d[2] >= conf and (only is None or d[1] in only))
            n_seg = Counter(s["cls"] for segs in events.values() for s in segs)
            print(f"\n== {rule}, conf >= {conf:g}: {sum(kept.values())} of the {total} detections are in the index "
                  f"({n_rows[rule]} reached the segment rule); segments: {dict(sorted(n_seg.items()))}")
            print(" detector alone:")
            agg = detector_alone(gt, events)
            for sc in sorted(agg):
                print(line(sc, agg[sc]))
            if args.db:
                print(" search (CLIP + these segments):")
                agg = through_search(gt, events, args.db)
                for sc in sorted(agg, key=lambda s: (s == "OVERALL", s)):
                    print(line(sc, agg[sc]))


if __name__ == "__main__":
    main()
