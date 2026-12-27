"""
A phone as the live camera, over Wi-Fi, with no app on the phone.

The phone opens a page of this server in its browser (a QR code on the computer leads to it). The page opens
the phone's camera, sends one JPEG at a time (POST /frame) and waits for the answer before sending the next,
exactly as the computer's own camera does over /live/ws. The frame goes through the same engine (live_engine)
and the computer's page shows the picture with the skeleton, the objects and the alerts (WS /live/phone/ws in
main.py).

Why a second listener: a phone's browser opens the camera only on an https page, and the computer's page is
http://localhost:8000. So POST /live/phone/start opens, in the same process, an https listener on the local
network (port 8443). It serves ONLY the phone page and the frame upload, and only with the key that is inside
the QR code (a new key every time the server starts). The rest of the API (upload, delete, ...) stays on
localhost. Nothing listens on the network until the user asks for the phone.

The certificate is self-signed (made once with openssl, kept in live/cert, never in git), so the phone shows
a warning the first time and the user chooses "continue".

Env:
    PHONE_PORT=8443        PHONE_HOST=0.0.0.0
    PHONE_CERT, PHONE_KEY  your own certificate files (then openssl is not needed)
"""
import json
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

from live_engine import engine

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE_HTML = os.path.join(HERE, "..", "phone.html")
CERT_DIR = os.path.join(HERE, "live", "cert")
PORT = int(os.environ.get("PHONE_PORT", "8443"))
HOST = os.environ.get("PHONE_HOST", "0.0.0.0")
MAX_FRAME = 2_000_000          # bytes; a 640 px JPEG is ~50 kB
SILENT = 3.0                   # s without a frame: the phone is gone, and another phone may take its place
CERT_DAYS = 365


class PhoneError(RuntimeError):
    """the phone connection cannot start; .code tells the page which explanation to show."""
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ the feed
class Feed:
    """The newest phone frame with its result, handed from the phone's listener to the computer's page.
    The two run on different threads (each server has its own event loop), hence the condition."""

    def __init__(self):
        self.key = secrets.token_urlsafe(6)
        self.cond = threading.Condition()
        self.seq, self.item = 0, None
        self.viewers = 0
        self.sender, self.seen = None, 0.0
        self.working = False        # a frame of the phone is in the models now (the first one loads them: seconds)

    def claim(self, sender):
        """one phone at a time: a second phone waits until the first has been silent for SILENT seconds."""
        with self.cond:
            now = time.monotonic()
            if self.sender not in (None, sender) and (self.working or now - self.seen < SILENT):
                return False
            self.sender, self.seen = sender, now
            return True

    def phone_on(self):
        return self.working or (self.sender is not None and time.monotonic() - self.seen < SILENT)

    def watch(self, on):
        with self.cond:
            self.viewers += 1 if on else -1

    def publish(self, jpeg, out):
        with self.cond:
            self.seq += 1
            self.item = (jpeg, out)
            self.cond.notify_all()

    def wait(self, after, timeout):
        """-> (seq, jpeg, result) of a frame newer than `after`, or None when none came within `timeout` s."""
        with self.cond:
            if self.seq <= after:
                self.cond.wait(timeout)
            if self.seq <= after:
                return None
            return (self.seq, *self.item)


feed = Feed()


# ------------------------------------------------------- what the phone reaches
phone_app = FastAPI(title="Security AI: phone camera", docs_url=None, redoc_url=None, openapi_url=None)

_EXPIRED = """<!doctype html><html lang="he" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<body style="background:#070b17;color:#eef2fb;font-family:system-ui,sans-serif;padding:32px;line-height:1.6">
<h2>הקישור הזה כבר לא בתוקף</h2><p>השרת במחשב הופעל מחדש. במחשב: מצלמה חיה, בוחרים "טלפון", לוחצים התחל,
וסורקים את קוד ה-QR החדש.</p></body></html>"""


def _key_ok(k):
    return secrets.compare_digest((k or "").encode(), feed.key.encode())


@phone_app.get("/")
def phone_page(k: str = ""):
    if not _key_ok(k):
        return HTMLResponse(_EXPIRED, status_code=403)
    return FileResponse(PHONE_HTML, media_type="text/html", headers={"Cache-Control": "no-store"})


@phone_app.post("/frame")
async def phone_frame(request: Request, k: str = "", id: str = ""):
    """one JPEG from the phone -> a short answer for the phone's status line. The full result goes to the
    computer's page through the feed."""
    if not _key_ok(k):
        raise HTTPException(403, "wrong key: scan the QR code again")
    if int(request.headers.get("content-length") or 0) > MAX_FRAME:
        raise HTTPException(413, "frame too big")
    data = await request.body()
    if len(data) > MAX_FRAME:
        raise HTTPException(413, "frame too big")
    if not feed.claim(id[:40]):
        return {"busy": True}                 # another phone is sending
    if not feed.viewers:
        return {"waiting": True}              # nobody watches on the computer: the models do not run
    feed.working = True
    try:
        out = await run_in_threadpool(engine.process, data)
    except Exception as e:  # noqa: BLE001  (model download failed, ...)
        engine.error = str(e)
        out = {"error": str(e)}
    finally:
        feed.working, feed.seen = False, time.monotonic()
    feed.publish(data, out)
    if "error" in out:
        return {"error": out["error"]}
    return {"ok": True, "ms": out["ms"], "people": len(out["persons"]),
            "alerts": [a.get("label") or a.get("description") or "" for a in out["alerts"]]}


# ------------------------------------------------------------- network address
def lan_ips():
    """this computer's addresses on the local network, the one that leads outside first."""
    ips = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))      # nothing is sent: it only asks which interface would be used
        ips.append(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    try:
        ips += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    seen = []
    for ip in ips:
        if ip not in seen and not ip.startswith(("127.", "169.254.", "0.")):
            seen.append(ip)
    return seen


# ----------------------------------------------------------------- certificate
def _openssl():
    """openssl is not on the PATH of a Windows cmd window, but Git for Windows brings one."""
    exe = shutil.which("openssl")
    if exe:
        return exe
    git = shutil.which("git")
    roots = [os.path.dirname(os.path.dirname(git))] if git else []
    roots += [os.path.join(os.environ.get(v, ""), "Git") for v in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData")
              if os.environ.get(v)]
    for root in roots:
        for sub in (("mingw64", "bin"), ("usr", "bin"), ("bin",)):
            exe = os.path.join(root, *sub, "openssl.exe")
            if os.path.isfile(exe):
                return exe
    return None


def certificate(ips, folder=None):
    """-> (cert file, key file): a self-signed certificate for these addresses. Made again when the computer
    has an address the certificate does not name, or when it is close to its end."""
    if os.environ.get("PHONE_CERT") and os.environ.get("PHONE_KEY"):
        return os.environ["PHONE_CERT"], os.environ["PHONE_KEY"]
    folder = folder or CERT_DIR
    cert, key, made = (os.path.join(folder, n) for n in ("cert.pem", "key.pem", "made.json"))
    try:
        with open(made, encoding="utf-8") as f:
            info = json.load(f)
        if (os.path.isfile(cert) and os.path.isfile(key) and set(ips) <= set(info["ips"])
                and time.time() - info["time"] < (CERT_DAYS - 30) * 86400):
            return cert, key
    except (OSError, ValueError, KeyError):
        pass
    exe = _openssl()
    if not exe:
        raise PhoneError("openssl", "openssl was not found (it comes with Git for Windows); "
                                    "or set PHONE_CERT and PHONE_KEY to certificate files")
    os.makedirs(folder, exist_ok=True)
    names = sorted(set(ips) | {"127.0.0.1"})
    cnf = os.path.join(folder, "openssl.cnf")
    with open(cnf, "w", encoding="ascii") as f:
        f.write("[req]\ndistinguished_name = dn\nx509_extensions = ext\nprompt = no\n"
                "[dn]\nCN = Security AI on this computer\n"
                "[ext]\nsubjectAltName = " + ", ".join(["DNS:localhost"] + ["IP:" + ip for ip in names]) + "\n"
                "keyUsage = digitalSignature, keyEncipherment\nextendedKeyUsage = serverAuth\n")
    r = subprocess.run([exe, "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-sha256", "-days", str(CERT_DAYS),
                        "-keyout", key, "-out", cert, "-config", cnf], capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not os.path.isfile(cert):
        raise PhoneError("openssl", "openssl could not make the certificate: " + (r.stderr or "").strip()[-300:])
    with open(made, "w", encoding="utf-8") as f:
        json.dump({"ips": names, "time": time.time()}, f)
    return cert, key


# ------------------------------------------------------------------- listener
_state = {"server": None, "thread": None, "port": None}
_start_lock = threading.Lock()


def running():
    return _state["thread"] is not None and _state["thread"].is_alive() and _state["server"].started


def info():
    """what the computer's page shows: the address the phone opens (one per network address)."""
    port = _state["port"] or PORT
    return {"running": running(), "port": port, "phone": feed.phone_on(),
            "urls": [f"https://{ip}:{port}/?k={feed.key}" for ip in lan_ips()]}


def start(host=None, port=None):
    """open the https listener (once) -> info(). Raises PhoneError with a reason the page can explain."""
    with _start_lock:
        ips = lan_ips()
        if not ips:
            raise PhoneError("network", "this computer is not connected to a network")
        if not running():
            import uvicorn
            cert, key = certificate(ips)
            port = port or PORT
            # log_config=None: the main server's logging stays as it is; no access log (a line per frame)
            server = uvicorn.Server(uvicorn.Config(phone_app, host=host or HOST, port=port, ssl_certfile=cert,
                                                   ssl_keyfile=key, lifespan="off", log_config=None,
                                                   access_log=False))
            thread = threading.Thread(target=server.run, name="phone-camera", daemon=True)
            thread.start()
            t0 = time.time()
            while not server.started:
                if not thread.is_alive() or time.time() - t0 > 15:
                    server.should_exit = True
                    raise PhoneError("port", f"port {port} could not be opened (is another program using it?); "
                                             "PHONE_PORT chooses another")
                time.sleep(0.05)
            _state.update(server=server, thread=thread, port=port)
            print(f"[phone] listening on https://{ips[0]}:{port} (only the phone page; key in the QR code)", flush=True)
        return info()


def stop():
    with _start_lock:
        if _state["server"] is not None:
            _state["server"].should_exit = True
            _state["thread"].join(timeout=5)
        _state.update(server=None, thread=None, port=None)


def qr_png(text, scale=8):
    """a QR code of the text, as PNG bytes (OpenCV has an encoder: no new dependency)."""
    q = cv2.QRCodeEncoder.create().encode(text)
    q = cv2.resize(q, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    q = cv2.copyMakeBorder(q, 2 * scale, 2 * scale, 2 * scale, 2 * scale, cv2.BORDER_CONSTANT, value=255)
    return cv2.imencode(".png", q)[1].tobytes()
