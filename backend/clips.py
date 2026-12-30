"""
עוזר לסרטונים שצילמנו. מריצים מתוך התיקייה backend:

    python clips.py prepare C:\\path\\to\\raw     ממיר את קובצי הטלפון ל-live/data/videos/<שם>.mp4 (H.264, קצב קבוע 30)
    python clips.py check                         בודק את הסרטונים ואת התיוג (live/data/labels.json) מול clips_plan.csv
    python clips.py from-sheet                    רק אם לא תייגתן בממשק: בונה labels.json מהזמנים שב-clips_plan.csv

clips_plan.csv צריך להיות ליד הקובץ הזה. לא משנה שום קוד קיים בפרויקט.
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "clips_plan.csv")
VIDEOS = os.path.join("live", "data", "videos")
LABELS = os.path.join("live", "data", "labels.json")
SCENARIOS = os.path.join("live", "scenarios.json")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm")
MIN_GAP = 6.0        # s between two events of one kind (rules rest 5 s after an alert)


def read_plan(path):
    """{clip: [(scenario, start, end), ...]}; a "none" row = a clip without events."""
    plan = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            clip = (r.get("clip") or "").strip()
            if not clip:
                continue
            rows = plan.setdefault(clip, [])
            if r["scenario"].strip() != "none":
                rows.append((r["scenario"].strip(), (r.get("start") or "").strip(), (r.get("end") or "").strip()))
    return plan


def scenarios():
    with open(SCENARIOS, encoding="utf-8") as f:
        return {k: v.get("name", k) for k, v in json.load(f).items() if not k.startswith("_")}


def read_labels():
    if not os.path.isfile(LABELS):
        return {"videos": {}}
    with open(LABELS, encoding="utf-8") as f:
        return json.load(f)


def seconds(text):
    """'12.5' or '0:12.5' -> 12.5"""
    out = 0.0
    for part in text.replace(",", ".").split(":"):
        out = out * 60 + float(part)
    return out


def probe(path):
    """-> (duration, width, height) or None"""
    import cv2
    cap = cv2.VideoCapture(path)
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    ok, frame = cap.read()
    cap.release()
    return (n / fps, frame.shape[1], frame.shape[0]) if ok and fps and n > 0 else None


def prepare(args):
    import imageio_ffmpeg
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    plan = read_plan(PLAN)
    os.makedirs(VIDEOS, exist_ok=True)
    files = sorted(f for f in os.listdir(args.raw) if f.lower().endswith(VIDEO_EXT))
    if not files:
        sys.exit(f"אין סרטונים ב-{args.raw}")
    for name in files:
        stem = os.path.splitext(name)[0]
        out = os.path.join(VIDEOS, stem + ".mp4")
        if stem not in plan:
            print(f"דילוג: {name} לא ברשימה (השם צריך להיות כמו בעמודה clip)")
            continue
        if os.path.exists(out) and not args.force:
            print(f"כבר קיים: {out} (‎--force כדי להמיר שוב)")
            continue
        tmp = out + ".part.mp4"
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", os.path.join(args.raw, name),
                            "-vf", "scale='min(1920,iw)':-2", "-r", "30", "-c:v", "libx264", "-crf", "18",
                            "-pix_fmt", "yuv420p", "-an", tmp], capture_output=True, text=True)
        if r.returncode:
            print(f"נכשל: {name}: {r.stderr.strip()[:300]}")
            if os.path.exists(tmp):
                os.remove(tmp)
            continue
        os.replace(tmp, out)
        print(f"הומר: {name} -> {out}")


def check(args):
    plan, names = read_plan(PLAN), scenarios()
    labels = read_labels()["videos"]
    bad = 0

    def say(clip, text):
        nonlocal bad
        bad += 1
        print(f"  ✗ {clip}: {text}")

    done = 0
    for clip, rows in plan.items():
        video = clip + ".mp4"
        path = os.path.join(VIDEOS, video)
        if not os.path.isfile(path):
            if video in labels:
                say(clip, "מתויג, אבל הסרטון לא נמצא בתיקיית הסרטונים")
            else:
                print(f"  - {clip}: עוד לא צולם")
            continue
        info = probe(path)
        if not info:
            say(clip, "הסרטון לא נפתח")
            continue
        dur, w, h = info
        if w < h:
            say(clip, f"צולם לאורך ({w}x{h}); צריך לרוחב")
        if video not in labels:
            say(clip, "עוד לא תויג (גם סרטון של 'כלום' צריך שמירה)")
            continue
        got = {q["scenario"]: q["expected"] for q in labels[video]["queries"]}
        missing = set(names) - set(got)
        if missing:
            say(clip, f"חסרים סוגי אירוע בתיוג: {', '.join(sorted(missing))}")
        want = {}
        for sc, _s, _e in rows:
            want[sc] = want.get(sc, 0) + 1
        for sc in names:
            n = len(got.get(sc, []))
            if n != want.get(sc, 0):
                say(clip, f"{names[sc]} ({sc}): סומנו {n} אירועים, בתוכנית {want.get(sc, 0)}")
            wins = sorted(got.get(sc, []))
            for s, e in wins:
                if e <= s or s < 0 or e > dur + 0.5:
                    say(clip, f"{sc}: הזמן {s}-{e} לא מתאים לסרטון באורך {dur:.1f} שניות")
            for a, b in zip(wins, wins[1:]):
                if b[0] - a[1] < MIN_GAP:
                    say(clip, f"{sc}: רק {b[0] - a[1]:.1f} שניות בין שני אירועים; הכלל עלול להתריע רק על הראשון")
        done += 1
    extra = sorted(v for v in labels if os.path.splitext(v)[0] not in plan)
    if extra:
        print("  בתיוג ולא בתוכנית (ייכנסו למדידה!): " + ", ".join(extra))
    print(f"\n{done} מתוך {len(plan)} סרטונים צולמו ותויגו, {bad} בעיות")
    sys.exit(1 if bad else 0)


def from_sheet(args):
    plan, names = read_plan(PLAN), scenarios()
    data, new, errors = read_labels(), {}, []
    for clip, rows in plan.items():
        path = os.path.join(VIDEOS, clip + ".mp4")
        if not os.path.isfile(path):
            print(f"  - {clip}: אין סרטון, דילוג")
            continue
        if any(not s or not e for _sc, s, e in rows):
            errors.append(f"{clip}: חסר start או end")
            continue
        wins = {}
        for sc, s, e in rows:
            if sc not in names:
                errors.append(f"{clip}: סוג אירוע לא מוכר: {sc}")
                continue
            try:
                a, b = round(seconds(s), 2), round(seconds(e), 2)
            except ValueError:
                errors.append(f"{clip}: זמן לא תקין: {s} / {e}")
                continue
            if b <= a:
                errors.append(f"{clip}: הסוף לפני ההתחלה ({s} / {e})")
            wins.setdefault(sc, []).append([a, b])
        info = probe(path)
        new[clip + ".mp4"] = {"category": "own", "duration": round(info[0], 2) if info else 0,
                              "labelled_at": time.strftime("%Y-%m-%d %H:%M"),
                              "queries": [{"scenario": sc, "text": t, "expected": sorted(wins.get(sc, []))}
                                          for sc, t in names.items()]}
    clash = sorted(set(new) & set(data["videos"]))
    if clash and not args.force:
        errors.append("כבר מתויגים ב-labels.json (‎--force כדי להחליף): " + ", ".join(clash))
    if errors:
        sys.exit("לא נשמר כלום:\n  " + "\n  ".join(errors))
    if os.path.isfile(LABELS):
        shutil.copy2(LABELS, LABELS + ".bak")
    os.makedirs(os.path.dirname(LABELS), exist_ok=True)
    data["videos"].update(new)
    with open(LABELS, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print(f"נשמרו {len(new)} סרטונים ב-{LABELS}")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare"); p.add_argument("raw"); p.add_argument("--force", action="store_true")
    sub.add_parser("check")
    p = sub.add_parser("from-sheet"); p.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(SCENARIOS):
        sys.exit("להריץ מתוך התיקייה backend")
    {"prepare": prepare, "check": check, "from-sheet": from_sheet}[args.cmd](args)


if __name__ == "__main__":
    main()
