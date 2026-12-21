"""使用独立临时家庭/图片验证归属、成员归档、备份和 API 契约。"""
import io
import sqlite3
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.config import settings
from api.main import app
from api.routers import tongue
from api.services import auth, database as db
from api.services.db import connection
from api.schemas.responses import ClassificationResult, DiagnosisReport


@pytest.fixture
def family_context(tmp_path, monkeypatch):
    root = tmp_path / "family_data"
    monkeypatch.setattr(settings, "data_root", root)
    monkeypatch.setattr(settings, "db_path", root / "test.db")
    monkeypatch.setattr(settings, "secret_key", "test-family-secret-" * 3)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(connection, "DB_PATH", settings.db_path)
    monkeypatch.setattr(connection, "_schema_ready", False)
    monkeypatch.setattr(tongue, "UPLOAD_DIR", settings.image_dir / "original")
    db.init_db()
    db.create_account("test_family_a", "unused-in-this-test")
    db.create_account("test_family_b", "unused-in-this-test")
    # 默认 require_user_consent=True，为避免现有归属测试因同意校验回归，
    # 在 fixture 中预先为两个账号记录同意。
    from api.services.db.accounts import record_consent
    record_consent(1, version="1.0")
    record_consent(2, version="1.0")
    headers_a = {"Authorization": "Bearer " + auth.create_token(1, "test_family_a")}
    headers_b = {"Authorization": "Bearer " + auth.create_token(2, "test_family_b")}
    return TestClient(app), headers_a, headers_b


def jpeg():
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (160, 120, 120)).save(buffer, format="JPEG")
    return buffer.getvalue()


def assert_private_response(response):
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["pragma"] == "no-cache"


def test_api_success_and_errors_are_not_cached(family_context):
    client, a, _ = family_context
    responses = [
        (client.get("/api/v1/members", headers=a), 200),
        (client.get("/api/v1/members"), 401),
        (client.get("/api/v1/nonexistent"), 404),
        (client.post("/api/v1/auth/login", json={}), 422),
    ]
    for response, expected_status in responses:
        assert response.status_code == expected_status
        assert_private_response(response)


def test_protected_image_success_and_errors_are_not_cached(family_context):
    client, a, b = family_context
    _, url = tongue._save_result_image(Image.new("RGB", (12, 12)), "segmented", account_id=1, member_id=1)
    # Image tags authenticate through the query string rather than an Authorization header.
    image = client.get(url, params={"token": a["Authorization"].removeprefix("Bearer ")})
    assert image.status_code == 200
    assert_private_response(image)
    for headers, expected_status in ((b, 404), ({}, 401)):
        response = client.get(url, headers=headers)
        assert response.status_code == expected_status
        assert_private_response(response)
    assert "no-store" not in client.get("/static/css/app.css").headers.get("cache-control", "")


def test_upload_has_owner_before_history_exists(family_context):
    client, a, b = family_context
    response = client.post("/api/v1/tongue/upload", headers=a,
                           files={"file": ("family.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200
    url = response.json()["data"]["image_url"]
    assert db.get_history_count() == 0
    assert db.get_image_asset(url, 1)["account_id"] == 1
    assert client.get(url, headers=a).status_code == 200
    assert client.get(url, headers=b).status_code == 404
    assert client.get(url).status_code == 401


@pytest.mark.parametrize("kind", ["segmented", "gradcam", "detection"])
def test_derived_images_keep_family_owner(family_context, kind):
    client, a, b = family_context
    _, url = tongue._save_result_image(Image.new("RGB", (12, 12)), kind,
                                       account_id=1, member_id=1)
    assert client.get(url, headers=a).status_code == 200
    assert client.get(url, headers=b).status_code == 404


def test_anomaly_list_and_stats_only_show_current_family(family_context):
    client, a, b = family_context
    member_b = db.add_member("测试家庭 B", account_id=2)["id"]
    db.save_inference_record({"request_id": "sample-a", "member_id": 1, "rejected": True})
    db.save_inference_record({"request_id": "sample-b", "member_id": member_b, "rejected": True})
    for headers, member_id in ((a, 1), (b, member_b)):
        rows = client.get("/api/v1/anomaly/list", headers=headers).json()["data"]
        assert len(rows) == 1 and rows[0]["member_id"] == member_id
        assert client.get("/api/v1/anomaly/stats", headers=headers).json()["data"]["total"] == 1
    db.create_account("empty_family", "unused")
    empty = {"Authorization": "Bearer " + auth.create_token(3, "empty_family")}
    assert client.get("/api/v1/anomaly/list", headers=empty).json()["data"] == []


def test_member_archive_preserves_history_owner(family_context):
    client, a, b = family_context
    member_id = db.add_member("待归档成员", account_id=2)["id"]
    history_id = db.save_history({"member_id": member_id, "suggestion": "家庭 B 测试记录"})
    assert client.delete(f"/api/v1/members/{member_id}", headers=b).status_code == 200
    assert db.get_member(member_id)["is_active"] == 0
    assert db.get_history_detail(history_id)["member_id"] == member_id
    assert client.get("/api/v1/members", headers=b).json()["data"] == []
    assert client.get(f"/api/v1/history/{history_id}", headers=a).status_code == 404
    assert client.get(f"/api/v1/history/{history_id}", headers=b).status_code == 200
    assert client.get("/api/v1/history", headers=b).json()["data"][0]["id"] == history_id
    assert client.get(f"/api/v1/profile?member_id={member_id}", headers=b).status_code == 404
    assert auth.get_account_member_ids({"id": 2}) == []


@pytest.mark.parametrize("full_backup", [False, True])
def test_backup_restores_committed_wal_records(family_context, tmp_path, full_backup):
    db.save_history({"member_id": 1, "suggestion": "先前记录"})
    held = sqlite3.connect(str(settings.db_path))
    try:
        held.execute("PRAGMA wal_autocheckpoint=0")
        held.execute("INSERT INTO history (member_id, created_at, suggestion) VALUES (1, ?, ?)",
                     ("2026-10-08 10:00:00", "已提交的 WAL 记录"))
        held.commit()
        expected = held.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        if full_backup:
            backup = db.backup_database(str(tmp_path / "backups"))
            from pathlib import Path
            path = Path(backup) / "tongue_health.db"
        else:
            path = db.backup_db_only(str(tmp_path / "backups"))
        restored = sqlite3.connect(str(path))
        try:
            assert restored.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            assert restored.execute("SELECT COUNT(*) FROM history").fetchone()[0] == expected == 2
        finally:
            restored.close()
    finally:
        held.close()


def test_legacy_assets_migrate_only_reliable_owner(family_context):
    client, a, b = family_context
    image_dir = settings.image_dir / "original" / "20261008"
    image_dir.mkdir(parents=True)
    known = image_dir / "legacy_known.jpg"
    temporary = image_dir / "legacy_temporary.jpg"
    known.write_bytes(jpeg())
    temporary.write_bytes(jpeg())
    known_url = "/uploads/20261008/legacy_known.jpg"
    db.save_history({"member_id": 1, "image_url": known_url})
    connection._schema_ready = False  # 模拟重启执行幂等升级。
    db.init_db()
    assert client.get(known_url, headers=a).status_code == 200
    assert client.get(known_url, headers=b).status_code == 404
    assert client.get("/uploads/20261008/legacy_temporary.jpg", headers=a).status_code == 404
    connection._schema_ready = False
    db.init_db()
    with db.conn_ctx() as conn:
        assert conn.execute("SELECT COUNT(*) FROM image_assets WHERE url=?", (known_url,)).fetchone()[0] == 1


def fake_result(include_images=False):
    classes = {task: ClassificationResult(name="测试", name_raw=raw, probability=0.8)
               for task, raw in (("color", "red"), ("coated", "white"),
                                 ("crack", "normal"), ("indent", "normal"))}
    return SimpleNamespace(classifications=classes, diagnosis=DiagnosisReport(text="测试报告"),
                           request_id="test-result", images={"segmented": Image.new("RGB", (10, 10))},
                           segmented_image="compatibility-image" if include_images else "",
                           gradcam_image="", detection_image="", detection={})


def test_analyze_returns_asset_urls_and_association_ids(family_context, monkeypatch):
    client, a, b = family_context
    calls = []
    def predict(content, *, generate_gradcam, include_images):
        calls.append((generate_gradcam, include_images))
        return fake_result(include_images)
    monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(predict=predict))
    response = client.post("/api/v1/tongue/analyze", headers=a,
                           files={"file": ("family.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert calls == [(False, False)]
    assert data["member_id"] == 1 and data["history_id"] is not None
    assert data["request_id"] == "test-result"
    assert data["segmented_image"] is None and data["gradcam_image_url"] is None
    assert client.get(data["segmented_image_url"], headers=a).status_code == 200
    assert client.get(data["segmented_image_url"], headers=b).status_code == 404


def test_analyze_switches_and_persistence_setting(family_context, monkeypatch):
    client, a, _ = family_context
    calls = []
    def predict(content, *, generate_gradcam, include_images):
        calls.append((generate_gradcam, include_images))
        result = fake_result(include_images)
        if generate_gradcam:
            result.images["gradcam"] = Image.new("RGB", (10, 10))
        return result
    monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(predict=predict))
    monkeypatch.setattr(settings, "enable_result_persistence", False)
    response = client.post("/api/v1/tongue/analyze", headers=a,
                           data={"generate_gradcam": "true", "include_images": "true"},
                           files={"file": ("family.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == 200
    data = response.json()["data"]
    assert calls == [(True, True)]
    assert data["gradcam_image_url"] and data["segmented_image"]
    assert data["history_id"] is None and db.get_history_count() == 0
    assert client.get(data["gradcam_image_url"], headers=a).status_code == 200


def test_timeout_keeps_slot_until_worker_finishes(family_context, monkeypatch):
    import asyncio
    import threading
    client, a, _ = family_context
    finished = threading.Event()
    def predict(content, **kwargs):
        time.sleep(0.08)
        finished.set()
        return fake_result()
    slots = asyncio.Semaphore(1)
    monkeypatch.setattr(tongue, "ANALYZE_SLOTS", slots)
    monkeypatch.setattr(tongue, "ANALYZE_TIMEOUT", 0.01)
    monkeypatch.setattr(tongue, "_get_inference_service", lambda: SimpleNamespace(predict=predict))
    # 同一个事件循环保持存活，让后台完成回调归还槽位。
    with client:
        response = client.post("/api/v1/tongue/analyze", headers=a,
                               files={"file": ("family.jpg", jpeg(), "image/jpeg")})
        assert response.status_code == response.json()["code"] == 504
        assert slots.locked() and not finished.is_set()
        assert finished.wait(1)
        for _ in range(100):
            if not slots.locked():
                break
            time.sleep(0.005)
        assert not slots.locked()


def test_trend_uses_latest_records_in_chronological_order(family_context):
    with db.conn_ctx() as conn:
        for day in range(1, 6):
            conn.execute("INSERT INTO history (member_id, created_at) VALUES (1, ?)",
                         (f"2026-10-0{day} 10:00:00",))
    rows = db.get_trend(limit=2, member_id=1)
    assert [row["created_at"] for row in rows] == ["2026-10-04 10:00:00", "2026-10-05 10:00:00"]


def test_parameter_errors_use_matching_http_status(family_context, monkeypatch):
    client, a, _ = family_context
    response = client.post("/api/v1/tongue/upload", headers=a,
                           files={"file": ("empty.jpg", b"", "image/jpeg")})
    assert response.status_code == response.json()["code"] == 422
    monkeypatch.setattr(settings, "max_file_size", 8)
    response = client.post("/api/v1/tongue/upload", headers=a,
                           files={"file": ("large.jpg", jpeg(), "image/jpeg")})
    assert response.status_code == response.json()["code"] == 413
    assert client.get("/api/v1/history?limit=0", headers=a).status_code == 422


def test_readiness_checks_loaded_models(family_context, monkeypatch):
    from api.services.model_manager import ModelManager
    client, _, _ = family_context
    monkeypatch.setattr(ModelManager, "_instance", None)
    assert client.get("/api/v1/health").status_code == 200
    response = client.get("/api/v1/ready")
    assert response.status_code == 503
    assert response.json()["data"]["checks"]["models_loaded"] is False
