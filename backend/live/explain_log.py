"""
Read a live decision log (live/logs/*.jsonl, written by the live server) and say why things happened:

    python live/explain_log.py                      # the newest log
    python live/explain_log.py live/logs/live_....jsonl
    python live/explain_log.py --rule r3 --person 2 --from 10 --to 15    # every check, frame by frame

For every rule: how the sentence was understood (the keyword parser, the language model's probabilities,
the thresholds, who decided). For every alert: the checks that were true at that moment. For a rule that
never fired: how often each of its checks failed, so you can see which model or threshold stopped it.
"""
import argparse
import glob
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "logs")


def newest_log():
    files = sorted(glob.glob(os.path.join(LOG_DIR, "*.jsonl")), key=os.path.getmtime)
    return files[-1] if files else None


def read(path):
    rules, frames = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["type"] == "rule":
                rules[rec["id"]] = rec
            elif rec["type"] == "frame":
                frames.append(rec)
    return rules, frames


def fmt_value(v):
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def fmt_check(c):
    name, value, need, ok = c
    mark = "✓" if ok else "✗"
    return f"{mark} {name}: {fmt_value(value)}" + (f"  (needs {need})" if need else "")


def explain_rule(rule):
    why = rule.get("why") or {}
    lines = [f'rule {rule["id"]}: "{rule["text"]}"  ->  {rule["label"]}  '
             f'(kind {rule["kind"]}, object {rule["object"] or "-"}, for {rule["duration"]}s)']
    for i, s in enumerate(rule.get("steps") or []):
        lines.append(f'   step {i + 1}: {s["label"]}  (kind {s["kind"]}, object {s["object"] or "-"})')
    if rule.get("steps"):
        lines.append(f'   up to {rule["window"]:g}s between steps')
        return lines + [f'   decided by: {why.get("decided") or rule.get("source")}']
    k = why.get("keywords")
    lines.append("   keywords read: " + (f'{k["kind"]} / {k["object"] or "-"}' if k else "nothing"))
    m = why.get("model")
    if m:
        t = why.get("thresholds") or {}
        lines.append(f'   language model ({m["encoder"]}): {m["kind"]} p={m["kind_p"]:.2f}, '
                     f'object {m["object"] or "-"} p={m["object_p"]:.2f}   '
                     f'thresholds: sure {t.get("sure")}, overrule {t.get("override")}, object {t.get("object")}')
    else:
        lines.append("   language model: not asked")
    lines.append(f'   decided by: {why.get("decided") or rule.get("source")}')
    return lines


def explain(path, only_rule=None, person=None, t_from=None, t_to=None):
    rules, frames = read(path)
    print(f"log: {path}   {len(frames)} frames with rules, {len(rules)} rules\n")
    for r in rules.values():
        if only_rule and r["id"] != only_rule:
            continue
        print("\n".join(explain_rule(r)))
        mine = [f for f in frames if r["id"] in f["rules"]]
        alerts = [(f, a) for f in mine for a in f["alerts"] if a["rule"] == r["id"]]
        if alerts:
            print(f"   {len(alerts)} alert(s):")
            for f, a in alerts:
                key = str(a["person"]) if a["person"] is not None else None
                checks = f["rules"][r["id"]]["checks"]
                shown = checks.get(key) if key in checks else next(iter(checks.values()), [])
                print(f'     at {f["t"]:.1f}s (frame {f["n"]}), person {a["person"]}: '
                      + "; ".join(fmt_check(c) for c in shown))
        else:
            fails, total = Counter(), 0
            best = (0.0, None)
            for f in mine:
                info = f["rules"][r["id"]]
                if info["progress"] > best[0]:
                    best = (info["progress"], f)
                for key, checks in info["checks"].items():
                    total += 1
                    for c in checks:
                        if not c[3] and c[0] != "rule":     # "rule" is the outcome, not a reason
                            fails[c[0]] += 1
            print(f"   no alert. Over {total} person-frames, the checks that failed:")
            for name, n in fails.most_common(5):
                print(f"     ✗ {name}: in {n} ({100 * n / max(total, 1):.0f}%)")
            if best[1] is not None:
                print(f'   closest: {100 * best[0]:.0f}% of the way at {best[1]["t"]:.1f}s')
        print()

    if only_rule:
        print(f"--- frame by frame, rule {only_rule}" + (f", person {person}" if person else ""))
        for f in frames:
            if only_rule not in f["rules"] or (t_from is not None and f["t"] < t_from) or (t_to is not None and f["t"] > t_to):
                continue
            objs = ", ".join(f'{o["cls"]} {o["conf"]:.2f}' for o in f["objects"]) or "no objects"
            for key, checks in f["rules"][only_rule]["checks"].items():
                if person is not None and key != str(person):
                    continue
                print(f'{f["t"]:6.1f}s  [{key}]  ' + "; ".join(fmt_check(c) for c in checks) + f"   | seen: {objs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", help="default: the newest file in live/logs")
    ap.add_argument("--rule", help="one rule id; also prints its checks frame by frame")
    ap.add_argument("--person", help="with --rule: only this person (track id)")
    ap.add_argument("--from", dest="t_from", type=float)
    ap.add_argument("--to", dest="t_to", type=float)
    args = ap.parse_args()
    path = args.log or newest_log()
    if not path:
        print(f"no log in {LOG_DIR}: run the live camera with a rule first")
        return
    explain(path, args.rule, args.person, args.t_from, args.t_to)


if __name__ == "__main__":
    main()
