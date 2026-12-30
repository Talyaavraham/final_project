"""
Approach 2 of the research question: a WEIGHTED SCORE over the same conditions that approach 1
(alert_rules.py, the rules the system runs) checks with hard yes / no thresholds.

    approach 1:  alert = Weapon AND NearHand AND RaisedArm             (hold / raise_object)
    approach 2:  score = w1*C_object + w2*C_hand + w3*C_raise + w4*C_together + w5*C_time,  alert when score >= threshold

Every C is a number from 0 to 1, for ONE wrist of ONE person and the object next to it, so that the
conditions cannot come from two different people. Over the last WINDOW seconds:
    object     the detector's confidence in the object, averaged over the frames (0 where it was not seen)
    hand       how close the wrist came to the object: 1 touching, 0 from HAND_FAR person-heights away
    raise      how high the wrist got: 0 at RAISE_LOW below the shoulder, 1 at the shoulder or above
    together   the wrist and the object move together: 1 when the gap between them stays the same
    time       the share of the frames in which the object was close to this wrist
An object nobody is near (or whose person has no skeleton) still scores, on `object` alone. A weak condition can be made
up for by strong ones, which AND does not allow.

The weights are positive and sum to 1, so they can be read: how much each condition counts. They are
learned (logistic regression) on the TRAINING videos only. The threshold is chosen there too.
Runs on the cache of live/perceive.py: no GPU, minutes.

    python live/weighted.py train   --gt eval/ground_truth_train.json --perception DIR_TRAIN --scenario weapon \\
        --out live/models/weighted_weapon.json
    python live/weighted.py compare --train-gt eval/ground_truth_train.json --train-perception DIR_TRAIN \\
        --gt eval/ground_truth_uca.json --perception DIR_TEST --model live/models/weighted_weapon.json --name weighted_weapon

compare is the experiment. For each budget of false alarms per hour, every method gets the setting (detector
confidence for a rule, threshold for the score) that catches most TRAINING events within the budget, and
that one setting is then measured on the test videos. No setting is chosen on the test videos.
The result json has the eval_alerts.py layout, so live/compare.py reads it.
"""
import argparse
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import alert_rules as ar                                                         # noqa: E402
import compare as cmp                                                            # noqa: E402
from eval_alerts import (load_gt, load_perception, make_rule, run_rule, score as score_alerts,  # noqa: E402
                         bootstrap, video_hours, RESULTS, SCENARIOS, SLACK_BEFORE, SLACK_AFTER)
from learned import _dist_to_box, _height, _kp, alerts_from, labels               # noqa: E402

CONDITIONS = ["object", "hand", "raise", "together", "time"]
OBJECT = {"weapon": "gun", "knife": "knife"}      # scenarios that are "a hand and an object"
# Scales of the conditions, set by hand (not tuned on any video); the weights and the threshold are what is learned.
WINDOW = 2.0        # s
HAND_FAR = 0.30     # person heights
HAND_CLOSE = 0.5    # `hand` from here up counts as close, for `time` and `together`
RAISE_LOW = 0.30    # person heights below the shoulder (about the elbow / hip)
GAP_CHANGE = 0.15   # person heights the wrist-object gap may change between two frames before `together` is 0
RULE_CONFS = (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8)
THRESHOLDS = tuple(round(0.02 * i, 2) for i in range(5, 50))
BUDGETS = (5, 10, 20, 40, 60)     # false alarms per hour


def _clip(x):
    return max(0.0, min(1.0, x))


def _pairs(fr, cls):
    """one frame -> {(person, wrist): what that wrist shows}, and the best object's confidence."""
    objs = [o for o in fr["objects"] if o["cls"] == cls]
    out = {}
    for i, p in enumerate(fr["persons"]):
        h = _height(p)
        for w in (ar.L_WRIST, ar.R_WRIST):
            pt = _kp(p, w)
            if pt is None:
                continue
            sh = _kp(p, ar.WRIST_SHOULDER[w])
            raised = _clip(1 - (pt[1] - sh[1]) / h / RAISE_LOW) if sh else 0.0
            best = (0.0, 0.0, None)                                  # hand, conf, offset wrist -> object
            for o in objs:
                near = _clip(1 - _dist_to_box(pt, o["box"]) / h / HAND_FAR)
                if near * o["conf"] > best[0] * best[1]:
                    b = o["box"]
                    best = (near, o["conf"], (((b[0] + b[2]) / 2 - pt[0]) / h, ((b[1] + b[3]) / 2 - pt[1]) / h))
            out[(ar._pid(p, i), w)] = (best[1], best[0], raised, best[2])
    return out, max((o["conf"] for o in objs), default=0.0)


def video_conditions(frames, cls, window=WINDOW):
    """-> (times, candidates): per frame, a list of condition vectors (one per wrist, plus the object alone)."""
    times, out, hist = [], [], []
    for fr in frames:
        pairs, seen = _pairs(fr, cls)
        hist.append((fr["t"], pairs, seen))
        while hist[0][0] < fr["t"] - window:
            hist.pop(0)
        n = max(3, len(hist))                      # one lucky frame at the start of a video is not consistency
        cands = [[sum(s for _, _, s in hist) / n, 0.0, 0.0, 0.0, 0.0]]
        for key in pairs:
            seq = [ps[key] for _, ps, _ in hist if key in ps]
            if not any(c for c, *_ in seq):
                continue                           # no object near this wrist: nothing beyond "the object alone"
            steps = [_clip(1 - math.dist(a[3], b[3]) / GAP_CHANGE)
                     for a, b in zip(seq, seq[1:]) if a[1] >= HAND_CLOSE and b[1] >= HAND_CLOSE]
            cands.append([sum(c for c, *_ in seq) / n, max(s[1] for s in seq), max(s[2] for s in seq),
                          sum(steps) / len(steps) if steps else 0.0,
                          sum(1 for s in seq if s[1] >= HAND_CLOSE) / n])
        times.append(fr["t"])
        out.append(cands)
    return times, out


def score_of(cond, weights):
    return sum(w * c for w, c in zip(weights, cond))


def video_scores(cands, weights):
    return [max(score_of(c, weights) for c in cs) for cs in cands]


def fit_weights(videos, rounds=5):
    """videos: [(cands per frame, label per frame)] -> weights (>= 0, sum 1). A frame's label says the event is
    in it, not whose hand it is, so each round takes the wrist that scores best and fits again."""
    import numpy as np
    from scipy.optimize import minimize
    y = np.array([l for _, ls in videos for l in ls], float)
    if not 0 < y.sum() < len(y):
        raise ValueError("training needs frames inside and outside events")
    sw = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))       # both classes count the same
    weights = [1 / len(CONDITIONS)] * len(CONDITIONS)
    for _ in range(rounds):
        X = np.array([max(cs, key=lambda c: score_of(c, weights)) for cands, _ in videos for cs in cands])

        def loss(p):
            z = X @ p[:-1] + p[-1]
            g = sw * (1 / (1 + np.exp(-np.clip(z, -30, 30))) - y)
            return ((sw * (np.logaddexp(0, z) - y * z)).sum() + 1e-4 * (p[:-1] ** 2).sum(),
                    np.append(X.T @ g + 2e-4 * p[:-1], g.sum()))

        p = minimize(loss, np.append(np.ones(len(CONDITIONS)), -1.0), jac=True, method="L-BFGS-B",
                     bounds=[(0, None)] * len(CONDITIONS) + [(None, None)]).x[:-1]
        if p.sum() <= 1e-9:
            raise ValueError("no condition separates the events from the rest of the training videos")
        new = (p / p.sum()).tolist()
        done = max(abs(a - b) for a, b in zip(new, weights)) < 1e-3
        weights = new
        if done:
            break
    return weights


def load_videos(gt, perception, scenario):
    """{video: (head, frames)} of the videos that have this scenario and a cache."""
    out = {}
    for v in sorted(gt):
        p = os.path.join(perception, v + ".jsonl")
        if scenario in gt[v] and os.path.isfile(p):
            out[v] = load_perception(p)
    if not out:
        sys.exit(f"no video with '{scenario}' has a perception cache in {perception}")
    return out


def summary(alerts, gt, scenario, hours):
    """alerts: {video: times} -> one method's entry, as in eval_alerts.py (without the interval)."""
    per, delays = {}, []
    for v, al in alerts.items():
        hits, d, false = score_alerts(gt[v][scenario], al)
        per[v] = {"events": len(gt[v][scenario]), "caught": hits, "alerts": [round(t, 1) for t in al],
                  "false": false, "hours": round(hours[v], 5)}
        delays += d
    ev, hit, fa = (sum(x[k] for x in per.values()) for k in ("events", "caught", "false"))
    h = sum(hours[v] for v in alerts)
    return {"videos": len(per), "hours": round(h, 3), "events": ev, "caught": hit, "recall": hit / ev if ev else None,
            "alerts": sum(len(x["alerts"]) for x in per.values()), "false": fa, "false_per_hour": fa / h if h else None,
            "median_delay": statistics.median(delays) if delays else None, "per_video": per}


def curves(videos, gt, scenario, weight_sets):
    """{method: {setting: summary}} on one set of videos: the hard rules over detector confidences,
    the scores over thresholds."""
    hours = {v: video_hours(*x) for v, x in videos.items()}
    with open(SCENARIOS, encoding="utf-8") as f:
        methods = json.load(f)[scenario]["methods"]
    out = {}
    for name, spec in methods.items():
        rule = make_rule(name, spec)
        out[name] = {c: summary({v: run_rule(rule, fr, c) for v, (_, fr) in videos.items()}, gt, scenario, hours)
                     for c in RULE_CONFS}
    conds = {v: video_conditions(fr, OBJECT[scenario]) for v, (_, fr) in videos.items()}
    for name, weights in weight_sets.items():
        s = {v: (t, video_scores(c, weights)) for v, (t, c) in conds.items()}
        out[name] = {thr: summary({v: alerts_from(t, p, thr) for v, (t, p) in s.items()}, gt, scenario, hours)
                     for thr in THRESHOLDS}
    return out


def pick(curve, budget):
    """the setting with the best recall within the false-alarm budget (fewer false alarms breaks a tie), or None."""
    ok = [(m["recall"] or 0, -m["false_per_hour"], s) for s, m in curve.items()
          if m["false_per_hour"] is not None and m["false_per_hour"] <= budget and m["caught"]]
    return max(ok)[2] if ok else None


def train(args):
    gt = load_gt(args.gt)
    videos = load_videos(gt, args.perception, args.scenario)
    data = []
    for v, (_, frames) in videos.items():
        times, cands = video_conditions(frames, OBJECT[args.scenario])
        data.append((cands, labels(times, gt[v][args.scenario])))
    try:
        weights = fit_weights(data)
    except ValueError as e:
        sys.exit(str(e))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"scenario": args.scenario, "object": OBJECT[args.scenario], "window": WINDOW,
                   "weights": dict(zip(CONDITIONS, (round(w, 4) for w in weights))), "train_gt": args.gt,
                   "train_videos": len(data), "train_frames": sum(len(l) for _, l in data),
                   "train_pos": sum(sum(l) for _, l in data)}, f, indent=1)
    print(f"{len(data)} training videos. weights: " + ", ".join(f"{c} {w:.2f}" for c, w in zip(CONDITIONS, weights)))
    print("saved", args.out)


def compare(args):
    with open(args.model, encoding="utf-8") as f:
        model = json.load(f)
    sc = model["scenario"]
    weight_sets = {"score, equal weights": [1 / len(CONDITIONS)] * len(CONDITIONS),
                   "score, learned weights": [model["weights"][c] for c in CONDITIONS]}
    tr_gt, te_gt = load_gt(args.train_gt), load_gt(args.gt)
    tr, te = load_videos(tr_gt, args.train_perception, sc), load_videos(te_gt, args.perception, sc)
    shared = sorted(set(tr) & set(te))
    if shared:
        sys.exit(f"{len(shared)} videos are both in training and in the test: " + ", ".join(shared[:5]))
    tr_c, te_c = curves(tr, tr_gt, sc, weight_sets), curves(te, te_gt, sc, weight_sets)
    main_m = "score, learned weights"
    lines = [f"{sc}: {len(tr)} training videos, {len(te)} test videos",
             "weights: " + ", ".join(f"{c} {w:.2f}" for c, w in model["weights"].items())]
    report = {"model": model, "gt": args.gt, "slack": [SLACK_BEFORE, SLACK_AFTER], "scenarios": {sc: {}}, "budgets": {}}
    for b in BUDGETS:
        lines += ["", f"budget: at most {b} false alarms per hour on the training videos",
                  f"  {'method':24s} {'setting':>7s} {'recall':>7s} {'95% CI':>9s} {'false/h':>8s} {'95% CI':>13s} {'delay':>6s}"]
        chosen = {}
        for m in te_c:
            s = pick(tr_c[m], b)
            if s is None:
                lines.append(f"  {m:24s} {'none fits the budget':>28s}")
                continue
            r = dict(te_c[m][s])
            r["setting"], r["ci95"] = s, bootstrap(r["per_video"])
            chosen[m] = report["scenarios"][sc][f"{m} (budget {b})"] = r
            ci, dly = r["ci95"], r["median_delay"]
            rec = f"{r['recall'] * 100:.1f}%" if r["recall"] is not None else "-"
            rci = f"{ci[0] * 100:.0f}-{ci[1] * 100:.0f}%" if ci and ci[0] is not None else "-"
            fci = f"{ci[2]:.1f}-{ci[3]:.1f}" if ci and ci[2] is not None else "-"
            lines.append(f"  {m:24s} {s:7.2f} {rec:>7s} {rci:>9s} {r['false_per_hour']:8.1f} {fci:>13s} "
                         f"{(f'{dly:.1f}s' if dly is not None else '-'):>6s}")
        report["budgets"][str(b)] = {m: r["setting"] for m, r in chosen.items()}
        for m in chosen:
            if main_m in chosen and m != main_m:
                d = cmp.paired(chosen[main_m]["per_video"], chosen[m]["per_video"], n=2000)
                (r, rl, rh), (f_, fl, fh) = d["d_recall"], d["d_fph"]
                lines.append(f"  learned score - {m}: recall {r * 100:+.1f} points ({rl * 100:+.1f} .. {rh * 100:+.1f}), "
                             f"false/h {f_:+.1f} ({fl:+.1f} .. {fh:+.1f})")
    lines += ["", "Settings are chosen on the training videos and measured on the test videos. 95% intervals: bootstrap over whole videos.",
              "An interval of a difference that contains 0 means the data cannot tell the two apart."]
    print("\n".join(lines))
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, args.name)
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    with open(out + ".txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nsaved {out}.json / .txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--gt", nargs="+", required=True)
    t.add_argument("--perception", required=True)
    t.add_argument("--scenario", required=True, choices=sorted(OBJECT))
    t.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--train-gt", nargs="+", required=True)
    c.add_argument("--train-perception", required=True)
    c.add_argument("--gt", nargs="+", required=True)
    c.add_argument("--perception", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--name", required=True)
    args = ap.parse_args()
    train(args) if args.cmd == "train" else compare(args)


if __name__ == "__main__":
    main()
