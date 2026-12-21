"""Analysis timing uses isolated transports and generated images, without models or user data."""
import asyncio
import io
import logging
import re
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from api.main import security_headers
from api.config import settings
from api.rate_limit import limiter
from api.routers import tongue
from api.services import auth


def _timings(response):
    return {name: float(duration) for name, duration in re.findall(
        r"([a-z_]+);dur=([0-9.]+)", response.headers["Server-Timing"])}


def _photo():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (180, 120, 120)).save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def client(monkeypatch):
    app = FastAPI()
    app.state.limiter = limiter
    app.middleware("http")(security_headers)
    app.include_router(tongue.router)
    app.dependency_overrides[auth.get_current_user] = lambda: {"id": 1}
    monkeypatch.setattr(tongue, "_check_consent", lambda user: None)
    monkeypatch.setattr(auth, "verify_member_access", lambda *args: None)
    monkeypatch.setattr(tongue, "_save_upload", lambda *args, **kwargs: "/uploads/test.jpg")
    monkeypatch.setattr(settings, "enable_result_persistence", False)
    classes = {
        task: SimpleNamespace(name=raw, name_raw=raw, probability=0.8)
        for task, raw in (("color", "red"), ("coated", "white"),
                          ("crack", "normal"), ("indent", "normal"))
    }
    result = SimpleNamespace(
        request_id="model-result-id", classifications=classes, images={}, detection={},
        diagnosis=SimpleNamespace(text="test", rejected=False, warnings=[]),
    )
    monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(
        predict=lambda *args, **kwargs: result))
    return TestClient(app)


def test_success_headers_stages_and_safe_logs(client, caplog):
    with caplog.at_level(logging.INFO):
        response = client.post("/api/v1/tongue/analyze?token=private-query-token",
                               files={"file": ("private-person.jpg", _photo(), "image/jpeg")},
                               headers={"X-Analysis-Request-ID": "untrusted-client-id"})
    assert response.status_code == 200
    assert response.json()["data"]["request_id"] == "model-result-id"
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["X-Analysis-Request-ID"])
    durations = _timings(response)
    assert set(durations) == {"app", "pipeline", "validate", "upload_store", "queue",
                              "inference", "report", "result_store", "persist"}
    assert all(duration >= 0 for duration in durations.values())
    assert durations["pipeline"] <= durations["app"] + 0.01
    logs = [record.getMessage() for record in caplog.records
            if "[AnalyzeTiming]" in record.getMessage() or "收到文件" in record.getMessage()]
    assert len(logs) == 2
    assert not any(secret in " ".join(logs) for secret in
                   ("private-person", "private-query-token", "untrusted-client-id", "/uploads/"))
    assert "status=200" in logs[-1]
    assert "private, no-store" == response.headers["Cache-Control"]


@pytest.mark.parametrize("kind,expected", [("invalid", 422), ("consent", 403), ("inference", 500)])
def test_errors_keep_json_and_timing(client, monkeypatch, kind, expected):
    data = _photo()
    if kind == "invalid":
        data = b"invalid image"
    elif kind == "consent":
        monkeypatch.setattr(tongue, "_check_consent", lambda user:
                            tongue._error(403, "need consent", {"consent_required": True}))
    elif kind == "inference":
        def fail(*args, **kwargs):
            raise RuntimeError("simulated failure")
        monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(predict=fail))
    response = client.post("/api/v1/tongue/analyze",
                           files={"file": ("test.jpg", data, "image/jpeg")})
    assert response.status_code == expected
    assert response.json()["code"] == expected
    assert response.headers["X-Analysis-Request-ID"]
    durations = _timings(response)
    assert {"app", "pipeline", "validate"} <= durations.keys()
    if kind == "inference":
        assert "inference" in durations
        assert "result_store" not in durations
    else:
        assert "upload_store" not in durations


def test_dependency_and_multipart_validation_errors_have_app_timing(client):
    def deny():
        raise HTTPException(401, "login required")
    client.app.dependency_overrides[auth.get_current_user] = deny
    response = client.post("/api/v1/tongue/analyze",
                           files={"file": ("test.jpg", _photo(), "image/jpeg")})
    assert response.status_code == 401
    assert set(_timings(response)) == {"app"}
    client.app.dependency_overrides[auth.get_current_user] = lambda: {"id": 1}
    response = client.post("/api/v1/tongue/analyze")
    assert response.status_code == 422
    assert set(_timings(response)) == {"app"}


@pytest.mark.parametrize("method,path", [("GET", "/api/v1/tongue/analyze"),
                                         ("POST", "/api/v1/tongue/analyze-extra"),
                                         ("POST", "/api/v1/tongue/upload")])
def test_only_exact_analysis_post_is_measured(client, method, path):
    response = client.request(method, path)
    assert "Server-Timing" not in response.headers
    assert "X-Analysis-Request-ID" not in response.headers


def test_app_duration_includes_delayed_multipart_receive():
    app = FastAPI()
    app.middleware("http")(security_headers)

    @app.post("/api/v1/tongue/analyze")
    async def receive(request: Request, file: UploadFile = File(...)):
        with tongue._analysis_stage(request, "pipeline"):
            return {"bytes": len(await file.read())}

    body = (b"--boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.jpg\"\r\n"
            b"Content-Type: image/jpeg\r\n\r\nphoto\r\n--boundary--\r\n")

    async def delayed_body():
        for chunk in (body[:40], body[40:100], body[100:]):
            await asyncio.sleep(0.04)
            yield chunk

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            return await ac.post("/api/v1/tongue/analyze", content=delayed_body(),
                                 headers={"Content-Type": "multipart/form-data; boundary=boundary"})

    response = asyncio.run(run())
    assert response.status_code == 200
    assert response.json() == {"bytes": 5}
    durations = _timings(response)
    assert durations["app"] >= 110
    assert durations["app"] - durations["pipeline"] >= 110
