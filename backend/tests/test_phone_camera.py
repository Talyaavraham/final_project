"""
A phone as the live camera (phone_camera.py): the phone's listener answers only with the key of the QR code,
its frames go through the engine only while the computer's page watches, and they reach that page.
The models are replaced by a fake, so nothing is downloaded.
"""
import base64
import ssl
import time

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main
import phone_camera


@pytest.fixture
def jpeg():
    return cv2.imencode(".jpg", np.full((48, 64, 3), 120, np.uint8))[1].tobytes()


@pytest.fixture
def feed(monkeypatch):
    """a new feed, and an engine that answers without models."""
    f = phone_camera.Feed()
    monkeypatch.setattr(phone_camera, "feed", f)
    calls = []

    def process(data):
        calls.append(data)
        return {"w": 64, "h": 48, "persons": [{"id": 1}], "objects": [], "progress": {}, "trace": {}, "ms": 5,
                "alerts": [{"rule": "r1", "label": "מישהו מרים יד", "person": 1}] if len(calls) == 2 else []}
    monkeypatch.setattr(phone_camera.engine, "process", process)
    monkeypatch.setattr(main.live, "start_stream", lambda: None)
    f.calls = calls
    return f


def test_the_phone_needs_the_key_of_the_qr_code(feed, jpeg):
    phone = TestClient(phone_camera.phone_app)
    assert phone.get("/").status_code == 403 and phone.get("/?k=guess").status_code == 403
    assert phone.post("/frame?k=guess", content=jpeg).status_code == 403
    page = phone.get("/?k=" + feed.key)
    assert page.status_code == 200 and "getUserMedia" in page.text
    # nothing else of the API is reachable through the phone's listener
    for path in ("/api", "/videos", "/live/rules", "/docs", "/openapi.json"):
        assert phone.get(path + "?k=" + feed.key).status_code == 404
    assert not feed.calls


def test_frames_run_only_while_the_computer_watches_and_reach_it(feed, jpeg):
    phone, computer = TestClient(phone_camera.phone_app), TestClient(main.app)
    url = "/frame?k=" + feed.key + "&id=phone-a"
    assert phone.post(url, content=jpeg).json() == {"waiting": True} and not feed.calls
    with computer.websocket_connect("/live/phone/ws") as ws:
        for _ in range(250):             # the socket opens a moment before the page is counted as a viewer
            if feed.viewers:
                break
            time.sleep(0.02)
        assert feed.viewers == 1
        assert phone.post(url, content=jpeg).json() == {"ok": True, "ms": 5, "people": 1, "alerts": []}
        out = ws.receive_json()
        while out.get("waiting"):
            out = ws.receive_json()
        assert base64.b64decode(out["jpeg"]) == jpeg and out["w"] == 64 and out["persons"] == [{"id": 1}]
        assert phone.post(url, content=jpeg).json()["alerts"] == ["מישהו מרים יד"]
        out = ws.receive_json()
        while out.get("waiting"):
            out = ws.receive_json()
        assert out["alerts"][0]["rule"] == "r1"
        # a second phone waits while the first one is sending
        assert phone.post("/frame?k=" + feed.key + "&id=phone-b", content=jpeg).json() == {"busy": True}
    # the page closed: the next frame is not run
    for _ in range(50):
        if not feed.viewers:
            break
        time.sleep(0.02)
    assert phone.post(url, content=jpeg).json() == {"waiting": True}
    assert len(feed.calls) == 2


def test_no_frame_means_a_waiting_message_that_says_if_the_phone_is_there(feed, jpeg, monkeypatch):
    computer = TestClient(main.app)
    with computer.websocket_connect("/live/phone/ws") as ws:
        assert ws.receive_json() == {"waiting": True, "phone": False}
        feed.claim("phone-a")
        assert ws.receive_json() == {"waiting": True, "phone": True}


def test_a_frame_that_is_too_big_is_refused(feed):
    phone = TestClient(phone_camera.phone_app)
    r = phone.post("/frame?k=" + feed.key, content=b"x" * (phone_camera.MAX_FRAME + 1))
    assert r.status_code == 413 and not feed.calls


def test_qr_code_says_the_phone_address(feed, monkeypatch):
    monkeypatch.setattr(phone_camera, "lan_ips", lambda: ["192.168.1.23", "10.0.0.7"])
    feed.key = "Ab3dEf9h"                # a fixed key: OpenCV's reader fails on about 1 in 300 random codes
    computer = TestClient(main.app)
    for i, ip in ((0, "192.168.1.23"), (1, "10.0.0.7"), (9, "10.0.0.7")):
        png = computer.get(f"/live/phone/qr?i={i}").content
        text = cv2.QRCodeDetector().detectAndDecode(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE))[0]
        assert text == f"https://{ip}:{phone_camera.PORT}/?k={feed.key}"


def test_start_explains_why_it_cannot(feed, monkeypatch):
    computer = TestClient(main.app)
    monkeypatch.setattr(phone_camera, "lan_ips", lambda: [])
    r = computer.post("/live/phone/start")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "network"
    monkeypatch.setattr(phone_camera, "lan_ips", lambda: ["192.168.1.23"])
    monkeypatch.setattr(phone_camera, "_openssl", lambda: None)
    monkeypatch.setattr(phone_camera, "CERT_DIR", "no-such-folder-for-this-test")
    monkeypatch.delenv("PHONE_CERT", raising=False)
    r = computer.post("/live/phone/start")
    assert r.status_code == 503 and r.json()["detail"]["code"] == "openssl"


@pytest.mark.skipif(phone_camera._openssl() is None, reason="openssl not installed")
def test_the_real_listener_over_https(feed, jpeg, tmp_path, monkeypatch):
    """the listener itself, on this computer only: a certificate is made, and a client that trusts exactly that
    certificate gets the page and sends a frame."""
    monkeypatch.setattr(phone_camera, "CERT_DIR", str(tmp_path))
    monkeypatch.setattr(phone_camera, "lan_ips", lambda: ["127.0.0.1"])
    monkeypatch.delenv("PHONE_CERT", raising=False)
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    try:
        info = phone_camera.start(host="127.0.0.1", port=port)
        assert info["running"] and info["urls"] == [f"https://127.0.0.1:{port}/?k={feed.key}"]
        assert phone_camera.start(host="127.0.0.1", port=port)["running"]        # a second start changes nothing
        trust = ssl.create_default_context(cafile=str(tmp_path / "cert.pem"))
        with httpx.Client(verify=trust) as phone:
            assert "getUserMedia" in phone.get(info["urls"][0]).text
            assert phone.get(f"https://127.0.0.1:{port}/?k=guess").status_code == 403
            assert phone.post(f"https://127.0.0.1:{port}/frame?k={feed.key}", content=jpeg).json() == {"waiting": True}
        with pytest.raises(httpx.ConnectError):          # without the certificate the connection is not trusted
            httpx.get(info["urls"][0])
    finally:
        phone_camera.stop()
    assert not phone_camera.running()
