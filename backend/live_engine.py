"""
Live mode: frames from the browser's camera -> people (pose skeleton, tracked)
+ objects (detectors) -> alert rules (alert_rules.py).

The browser sends one JPEG at a time over the WebSocket /live/ws and waits for
the answer before sending the next one, so the server always works on the
newest frame and nothing piles up when the models are slower than the camera.

Env:
    LIVE_POSE=yolov8n-pose.pt       pose model (yolov8s-pose.pt: better, slower)
    LIVE_DET=yolov8n.pt             object detector(s), comma separated (COCO has 'knife')
    LIVE_EXTRA=security.pt          extra detectors (gun / knife / fire / smoke); default: security.pt if present
    LIVE_CONF=0.25  LIVE_IMGSZ=640  LIVE_DEVICE=0 (GPU) / cpu
"""
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

import alert_rules

HERE = os.path.dirname(os.path.abspath(__file__))
POSE_MODEL = os.environ.get("LIVE_POSE", "yolov8n-pose.pt")
DET_MODELS = [m.strip() for m in os.environ.get("LIVE_DET", "yolov8n.pt").split(",") if m.strip()]
# "model=cls+cls" keeps only those classes of that model. security_v3.pt (2026-11-25) sees knives and guns in
# CCTV that security.pt never saw, but on UCF-Crime it saw fire in 27% of the fire events against 84% for
# security.pt: so each does what it is good at (live/results/ucf_2026-11-25_sec3).
if os.path.isfile(os.path.join(HERE, "security_v3.pt")):
    _default_extra = "security.pt=fire+smoke,security_v3.pt=gun+knife"
elif os.path.isfile(os.path.join(HERE, "security.pt")):
    _default_extra = "security.pt"
else:
    _default_extra = ""
EXTRA_MODELS = [m.strip() for m in os.environ.get("LIVE_EXTRA", _default_extra).split(",") if m.strip()]
CONF = float(os.environ.get("LIVE_CONF", "0.25"))
# Decision log: one JSON line per frame that has rules, with every model's confidences and every check of every
# rule (passed or not), and one line per rule added with how the sentence was understood. LIVE_LOG=0 turns it off.
# Read it with: python live/explain_log.py   (the newest log)
LOG = os.environ.get("LIVE_LOG", "1") != "0"
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "logs")

# Developer mode: thresholds that can be changed while the camera runs (GET / POST /live/settings).
# name -> (module, variable, min, max, step, what it is). Changes last until the server restarts, and each
# change is written to the decision log, so a log always says which thresholds it ran with.
_THIS = sys.modules[__name__]
SETTINGS = {
    "detector_conf": (_THIS, "CONF", 0.05, 0.95, 0.05, "הגלאים: ביטחון מינימלי לחפץ"),
    "keypoint_conf": (alert_rules, "KPT_CONF", 0.05, 0.95, 0.05, "שלד: ביטחון מינימלי לנקודה (פרק כף יד, כתף)"),
    "touch_memory": (alert_rules, "TOUCH_MEMORY", 0.0, 5.0, 0.1, "כמה שניות זוכרים שיד נגעה בחפץ"),
    "run_speed": (alert_rules, "RUN_SPEED", 0.5, 4.0, 0.1, "ריצה: מהירות מינימלית (גבהי-גוף לשנייה)"),
    "approach_drop": (alert_rules, "APPROACH_DROP", 0.1, 2.0, 0.1, "התקרבות: בכמה המרחק ירד (גבהי-גוף)"),
    "approach_near": (alert_rules, "APPROACH_NEAR", 0.3, 3.0, 0.1, "התקרבות: מרחק סופי מקסימלי (גבהי-גוף)"),
}
DEFAULTS = {name: getattr(mod, var) for name, (mod, var, *_rest) in SETTINGS.items()}


def get_settings():
    return [{"name": n, "value": getattr(mod, var), "default": DEFAULTS[n], "min": lo, "max": hi, "step": st,
             "label": label} for n, (mod, var, lo, hi, st, label) in SETTINGS.items()]


def set_settings(values):
    """{name: value} (None = back to the default) -> the settings after the change. Unknown names raise KeyError."""
    for name, v in values.items():
        mod, var, lo, hi, _st, _label = SETTINGS[name]
        setattr(mod, var, DEFAULTS[name] if v is None else min(hi, max(lo, float(v))))
    return get_settings()
IMGSZ = int(os.environ.get("LIVE_IMGSZ", "640"))
DEVICE = os.environ.get("LIVE_DEVICE") or None
# CPU threads for PyTorch. The YOLO library sets min(8, cores - 1) when it starts a predictor. On Maya's laptop
# (12 threads, a hybrid Intel CPU) 4 threads were the fastest, ~30% faster than the library's 8
# (live/results/speed_MayaL_2026-11-29.txt). LIVE_THREADS=0 leaves the library's choice.
THREADS = int(os.environ.get("LIVE_THREADS") or min(4, os.cpu_count() or 1))
# A detector runs only when a rule asks for one of its classes: a "raise a
# hand" rule needs the pose model alone, which is ~3x faster on a CPU than
# pose + COCO + security.pt on every frame.


def model_spec(spec):
    """'security_v3.pt=gun+knife' -> ('security_v3.pt', {'gun', 'knife'}); 'yolov8n.pt' -> ('yolov8n.pt', None)."""
    name, _, only = spec.partition("=")
    classes = {alert_rules.RENAME.get(c.strip().lower(), c.strip().lower()) for c in only.split("+") if c.strip()}
    return name.strip(), classes or None


def _resolve(name):
    """model files that sit next to this file (security.pt) work from any cwd."""
    local = os.path.join(HERE, name)
    return local if os.path.isfile(local) else name


def _steps(rule):
    """what the decision log keeps of a sequence besides what every rule has."""
    if rule["kind"] != "sequence":
        return {}
    return {"window": rule["window"],
            "steps": [{"label": s["label"], "kind": s["kind"], "object": s["object"]} for s in rule["steps"]]}


class LiveEngine:
    def __init__(self):
        self.lock = threading.Lock()          # one frame through the models at a time
        self.rules_lock = threading.Lock()
        self.pose = None
        self.detectors, self.only = [], []
        self.error = None
        self.rules = []
        self.evaluator = alert_rules.Evaluator(trace=LOG)
        self.log_file = None
        self.frame_no = 0

    # ------------------------------------------------------------ decision log
    def _log(self, record):
        if not LOG:
            return
        try:
            if self.log_file is None:
                os.makedirs(LOG_DIR, exist_ok=True)
                name = time.strftime("live_%Y-%m-%d_%H-%M-%S.jsonl")
                self.log_file = open(os.path.join(LOG_DIR, name), "a", encoding="utf-8")
                print(f"[live] decision log: {os.path.join(LOG_DIR, name)}", flush=True)
            self.log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.log_file.flush()
        except OSError as e:          # a full disk must not stop the camera
            print(f"[live] decision log not written: {e}", flush=True)

    # ------------------------------------------------------------ models
    def load(self):
        if self.pose is not None:
            return
        from ultralytics import YOLO
        self.pose = YOLO(_resolve(POSE_MODEL))
        self.detectors, self.only = [], []
        for spec in DET_MODELS + EXTRA_MODELS:
            name, only = model_spec(spec)
            self.detectors.append(YOLO(_resolve(name)))
            self.only.append(only)

    def classes(self):
        """class names the detectors know (for the rule parser)."""
        if not self.detectors:
            return alert_rules.DEFAULT_CLASSES
        names = {"person"}
        for d, only in zip(self.detectors, self.only):
            names |= {alert_rules.RENAME.get(str(n).lower(), str(n).lower()) for n in d.names.values()} & (only or set(
                alert_rules.RENAME.get(str(n).lower(), str(n).lower()) for n in d.names.values()))
        return sorted(names)

    def info(self):
        return {"pose": POSE_MODEL, "detectors": DET_MODELS + EXTRA_MODELS,
                "loaded": self.pose is not None, "error": self.error}

    # ------------------------------------------------------------ rules
    def add_rule(self, rule):
        """-> the rule kept: an existing one when the same alert is already set."""
        key = alert_rules.rule_key             # same alert = same rule
        with self.rules_lock:
            for r in self.rules:
                if key(r) == key(rule):
                    return r, False
            self.rules.append(rule)
        self._log({"type": "rule", "time": time.strftime("%H:%M:%S"), "id": rule["id"], "text": rule["text"],
                   "label": rule["label"], "kind": rule["kind"], "object": rule["object"],
                   "duration": rule["duration"], "source": rule["source"], "why": rule.get("why"),
                   **_steps(rule)})
        print(f"[live] rule: {rule['label']}  kind={rule['kind']} object={rule['object'] or '-'} "
              f"hands={rule.get('hands', 0)} duration={rule['duration']}s  by={rule['source']}  <- \"{rule['text']}\"", flush=True)
        return rule, True

    def remove_rule(self, rule_id):
        with self.rules_lock:
            n = len(self.rules)
            self.rules = [r for r in self.rules if r["id"] != rule_id]
            return len(self.rules) < n

    def list_rules(self):
        with self.rules_lock:
            return list(self.rules)


    def frame_record(self, rules, persons, objects, alerts, progress, now):
        """one line of the decision log: what each model saw, with its confidence, and every check of every rule."""
        return {"type": "frame", "n": self.frame_no, "t": round(now - self.evaluator.start, 2) if self.evaluator.start is not None else 0.0,
                "detector_min_conf": CONF, "keypoint_min_conf": alert_rules.KPT_CONF,
                "persons": [{"id": p["id"], "conf": p.get("conf"),
                             "wrists": [p["kpts"][alert_rules.L_WRIST][2], p["kpts"][alert_rules.R_WRIST][2]]}
                            for p in persons],
                "objects": [{"cls": o["cls"], "conf": o["conf"]} for o in objects],
                "rules": {r["id"]: {"label": r["label"], "progress": progress.get(r["id"], 0.0),
                                    "checks": self.evaluator.trace.get(r["id"], {})} for r in rules},
                "alerts": [{"rule": a["rule"], "label": a["label"], "person": a["person"]} for a in alerts]}

    # ------------------------------------------------------------ frames
    def start_stream(self):
        """a new camera / connection: new track ids, no timing left over."""
        with self.lock:
            if self.pose is not None:
                for tracker in getattr(getattr(self.pose, "predictor", None), "trackers", None) or []:
                    tracker.reset()
            self.evaluator.reset()
            if self.log_file is not None:     # a new camera / connection: a new log file
                self.log_file.close()
                self.log_file = None
            self.frame_no = 0
            for r in self.list_rules():       # the rules that are on, at the top of the new file
                self._log({"type": "rule", "time": time.strftime("%H:%M:%S"), "id": r["id"], "text": r["text"],
                           "label": r["label"], "kind": r["kind"], "object": r["object"],
                           "duration": r["duration"], "source": r["source"], "why": r.get("why"), **_steps(r)})

    def perceive(self, frame, wanted=None, conf=None):
        """One frame -> (persons, objects). The pose model tracks people across
        calls. `wanted`: object classes to detect (a detector that knows none
        of them is skipped); None = every class except person. Call with the
        lock held. Shared by the live server and live/perceive.py."""
        self.load()
        if THREADS:
            import torch
            if torch.get_num_threads() != THREADS:      # the library resets it when a predictor starts
                torch.set_num_threads(THREADS)
        r = self.pose.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=IMGSZ,
                            device=DEVICE, verbose=False)[0]
        persons = _people(r)
        objects = []
        for d, only in zip(self.detectors, self.only):
            names = {alert_rules.RENAME.get(str(n).lower(), str(n).lower()) for n in d.names.values()}
            if only:
                names &= only
            if wanted is not None and not wanted & names:
                continue
            res = d.predict(frame, conf=CONF if conf is None else conf, imgsz=IMGSZ, device=DEVICE, verbose=False)[0]
            for box, c, sc in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
                name = str(d.names[int(c)]).lower()
                name = alert_rules.RENAME.get(name, name)
                if name != "person" and name in names and (wanted is None or name in wanted):
                    objects.append({"cls": name, "conf": round(sc, 3), "box": [round(v, 1) for v in box]})
        return persons, objects

    def process(self, jpeg: bytes) -> dict:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return {"error": "bad frame"}
        t0 = time.time()
        with self.lock:
            rules = self.list_rules()
            wanted = set().union(*(alert_rules.rule_objects(x) for x in rules)) if rules else set()
            persons, objects = self.perceive(frame, wanted)
            now = time.monotonic()
            alerts, progress = self.evaluator.step(rules, persons, objects, now)
            self.frame_no += 1
            if rules:
                self._log(self.frame_record(rules, persons, objects, alerts, progress, now))
        for a in alerts:   # visible in the server window, for debugging
            print(f"[live] ALERT: {a['label']}  (rule {a['rule']}, person {a['person']})", flush=True)
        h, w = frame.shape[:2]
        return {"w": w, "h": h, "persons": persons, "objects": objects, "alerts": alerts,
                "progress": progress, "trace": self.evaluator.trace, "ms": round((time.time() - t0) * 1000)}

    def change_settings(self, values):
        out = set_settings(values)
        self._log({"type": "settings", "time": time.strftime("%H:%M:%S"),
                   "values": {s["name"]: s["value"] for s in out}})
        return out


def _people(r):
    if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
        return []
    ids = r.boxes.id.int().tolist() if r.boxes.id is not None else [-1] * len(r.boxes)
    confs = r.boxes.conf.tolist() if r.boxes.conf is not None else [None] * len(r.boxes)
    xy = r.keypoints.xy.cpu().numpy()
    kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(xy.shape[:2])
    out = []
    for i, box in enumerate(r.boxes.xyxy.tolist()):
        out.append({"id": ids[i], "conf": None if confs[i] is None else round(float(confs[i]), 3),
                    "box": [round(v, 1) for v in box],
                    "kpts": [[round(float(x), 1), round(float(y), 1), round(float(c), 3)]
                             for (x, y), c in zip(xy[i], kc[i])]})
    return out


engine = LiveEngine()
