"""History failures remain visible without discarding a successful analysis."""
import io
from types import SimpleNamespace

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from api.config import settings
from api.main import app
from api.routers import tongue
from api.services import auth


@pytest.fixture
def analysis_client(monkeypatch):
    calls = {"predictions": 0, "saved_members": []}
    result = SimpleNamespace(
        classifications={task: SimpleNamespace(name=raw, name_raw=raw, probability=.8)
                         for task, raw in (("color", "red"), ("coated", "white"),
                                           ("crack", "normal"), ("indent", "normal"))},
        diagnosis=SimpleNamespace(text="test report", warnings=[], rejected=False),
        request_id="persistence-fixture", images={}, detection={},
    )
    def predict(*args, **kwargs):
        calls["predictions"] += 1
        return result
    app.dependency_overrides[auth.get_current_user] = lambda: {"id": 1}
    monkeypatch.setattr(auth, "verify_member_access", lambda *args: None)
    monkeypatch.setattr(tongue, "_check_consent", lambda user: None)
    monkeypatch.setattr(tongue, "_save_upload", lambda *args, **kwargs: "/uploads/fixture.jpg")
    monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(predict=predict))
    try:
        yield TestClient(app), calls
    finally:
        app.dependency_overrides.pop(auth.get_current_user, None)


@pytest.mark.parametrize("mode,status,history_id", [
    ("saved", "saved", 42), ("exception", "failed", None),
    ("invalid_id", "failed", None), ("disabled", "disabled", None),
])
def test_analysis_reports_storage_outcome(analysis_client, monkeypatch, mode, status, history_id):
    client, calls = analysis_client
    monkeypatch.setattr(settings, "enable_result_persistence", mode != "disabled")
    def save(result, member_id, image_url, report, paths, image_urls=None):
        calls["saved_members"].append(member_id)
        if mode == "exception":
            raise RuntimeError("internal database detail must not reach the user")
        return None if mode == "invalid_id" else 42
    monkeypatch.setattr(tongue, "_persist_diagnosis", save)
    photo = io.BytesIO()
    Image.new("RGB", (32, 32), (150, 90, 100)).save(photo, format="JPEG")
    response = client.post("/api/v1/tongue/analyze", data={"member_id": "14"},
                           files={"file": ("fixture.jpg", photo.getvalue(), "image/jpeg")})
    assert response.status_code == 200
    data = response.json()["data"]
    assert response.json()["code"] == 0
    assert data["request_id"] == "persistence-fixture" and data["member_id"] == 14
    assert data["suggestion"] == "test report" and data["color"]["name_raw"] == "red"
    assert data["history_id"] == history_id
    assert data["persistence_status"] == status
    assert data["persistence_message"]
    assert "internal database detail" not in response.text
    assert calls["predictions"] == 1
    assert calls["saved_members"] == ([] if mode == "disabled" else [14])
