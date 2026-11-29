"""
Research sub-question 4: how many frames per second does the live system process on THIS computer?

Runs the live perception (live_engine.LiveEngine.perceive, exactly what the camera path runs per frame) on
frames of a video, resized to a webcam's 640x480, once per set of models that a rule makes run:

    pose only                       "someone raises a hand", "more than 3 people"
    pose + COCO                     "someone holds a phone / bottle"
    pose + COCO + security_v3       "someone raises / holds a knife or a gun"
    pose + COCO + security.pt       "fire", "someone sets a fire"
    everything                      several rules at once

    python live/speed_bench.py                   # a video from backend/videos, 60 frames per row
    python live/speed_bench.py --video X.mp4 --frames 100

The JPEG decode of the frame (the browser sends JPEGs) is timed too. Writes live/results/speed_<computer>.txt.
The first frames warm the models up and are not counted.
"""
import argparse
import glob
import os
import platform
import socket
import statistics
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(HERE)
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)
import live_engine  # noqa: E402

ROWS = [   # name, the object classes a rule asks for (live_engine runs only detectors that know one of them)
    ("pose only (hands up, people count)", set()),
    ("pose + COCO (phone, bottle)", {"cell phone", "bottle"}),
    ("pose + COCO + security_v3 (knife / gun)", {"knife", "gun"}),
    ("pose + COCO + security.pt (fire)", {"fire", "smoke"}),
    ("everything (several rules)", None),
]
WARMUP = 5


def frames_of(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or n
    step = max(1, total // (n + WARMUP))
    out, i = [], 0
    while len(out) < n + WARMUP:
        cap.set(cv2.CAP_PROP_POS_FRAMES, (i * step) % max(1, total))
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.imencode(".jpg", cv2.resize(fr, (640, 480)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        i += 1
    if len(out) <= WARMUP:
        sys.exit(f"could not read frames from {path}")
    return out


def device_name():
    try:
        import torch
        if live_engine.DEVICE not in (None, "cpu") and torch.cuda.is_available():
            return "GPU " + torch.cuda.get_device_name(0)
        return f"CPU ({os.cpu_count()} threads)"     # torch's own count shows per row: the library sets it at the first frame
    except Exception:  # noqa: BLE001
        return "CPU"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=None)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--threads", default="", help='CPU threads to try, e.g. "1,4,8,12" (default: as the library sets)')
    args = ap.parse_args()
    video = args.video or next(iter(sorted(glob.glob(os.path.join(BACKEND, "videos", "*.mp4")))), None)
    if not video:
        sys.exit("no video: pass --video PATH")
    jpegs = frames_of(video, args.frames)
    eng = live_engine.LiveEngine()
    eng.load()
    lines = [f"computer: {platform.node() or socket.gethostname()} | {platform.processor() or platform.machine()} | "
             f"{platform.system()} {platform.release()} | {device_name()}",
             f"models: pose {live_engine.POSE_MODEL}, detectors {live_engine.DET_MODELS + live_engine.EXTRA_MODELS}, "
             f"imgsz {live_engine.IMGSZ}",
             f"video: {os.path.basename(video)}, {len(jpegs) - WARMUP} frames resized to 640x480 (after {WARMUP} warm-up)",
             "",
             f"{'what runs':42s} {'ms/frame':>9s} {'p90 ms':>7s} {'fps':>6s}"]
    print("\n".join(lines), flush=True)
    thread_list = [int(t) for t in args.threads.split(",") if t.strip()] or [live_engine.THREADS]
    for threads in thread_list:
      live_engine.THREADS = threads
      if len(thread_list) > 1 or threads:
          lines.append(f"--- {threads} CPU threads" if threads else "--- threads as the library sets them")
          print(lines[-1], flush=True)
      for name, wanted in ROWS:
        times = []
        for k, jpg in enumerate(jpegs):
            t0 = time.perf_counter()
            frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
            with eng.lock:
                eng.perceive(frame, wanted=wanted)
            if k >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000)
        ms = statistics.mean(times)
        p90 = sorted(times)[int(0.9 * (len(times) - 1))]
        import torch
        line = f"{name:42s} {ms:9.0f} {p90:7.0f} {1000 / ms:6.1f}   (torch threads {torch.get_num_threads()})"
        lines.append(line)
        print(line, flush=True)
        eng.start_stream()                         # new track ids between rows
    lines += ["",
              "fps = frames the system can analyse per second. The live page sends the next frame only when the last",
              "one is answered, so this is also how often a rule is checked. A rule that must hold for D seconds (e.g.",
              "raising a knife, 0.5 s) alerts about D + 1/fps seconds after the action starts."]
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    host = "".join(c for c in (platform.node() or "this") if c.isalnum() or c in "-_") or "this"
    out = os.path.join(HERE, "results", f"speed_{host}.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
