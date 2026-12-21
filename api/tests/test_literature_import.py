"""通过真实 multipart 接口导入文献包，全部请求限于独立 TestClient/临时库。"""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from api.config import settings
from api.routers import knowledge
from api.services import auth
from api.services.knowledge_base import KnowledgeBase


PROJECT_ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("test_literature_import_script", PROJECT_ROOT / "scripts" / "import_tongue_literature.py")
importer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(importer)


@pytest.fixture
def import_api(tmp_path, monkeypatch):
    temporary_kb = KnowledgeBase()
    temporary_kb.db_path = str(tmp_path / "literature_import.db")
    temporary_kb.init_table()
    monkeypatch.setattr(knowledge, "kb", temporary_kb)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "secret_key", "synthetic-literature-import-secret-" * 2)
    app = FastAPI()
    app.include_router(knowledge.router)
    state = SimpleNamespace(app=app, kb=temporary_kb, requests=[], login_calls=0)

    @app.middleware("http")
    async def record_request(request, call_next):
        state.requests.append({"method": request.method, "path": request.url.path,
                               "content_type": request.headers.get("content-type", "")})
        return await call_next(request)

    @app.post("/api/v1/auth/login")
    async def login(body: dict):
        state.login_calls += 1
        if body.get("username") != "import_test_user" or body.get("password") != "test-only-password":
            raise HTTPException(401, "测试登录未通过")
        return {"code": 0, "data": {"token": auth.create_token(93, "import_test_user", role="admin")}}

    # 脚本仍使用自己的 httpx.Client 构造入口，但所有 HTTP 均落在 ASGI 内存应用。
    def client_factory(*, base_url, timeout):
        return TestClient(app, base_url=base_url)
    monkeypatch.setattr(importer.httpx, "Client", client_factory)
    return state


def run_import(password="test-only-password"):
    return importer.import_documents("http://testserver", "import_test_user", password)


def test_eight_txt_documents_import_via_multipart_with_provenance_and_skip_second_run(import_api):
    manifest = json.loads((importer.BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["documents"]) == 8
    report = run_import()
    assert report["created_count"] == 8 and report["skipped_count"] == 0
    assert len(import_api.kb.list_docs(limit=100)) == 8
    for entry, created in zip(manifest["documents"], report["created"]):
        saved = import_api.kb.get_doc(created["id"])
        expected = (importer.BUNDLE / entry["file"]).read_text(encoding="utf-8")
        expected = expected.replace("\r\n", "\n").replace("\r", "\n")
        assert saved["content"] == expected
        assert saved["title"] == entry["title"]
        assert saved["source_type"] == "literature_summary"
        assert saved["source_url"] == entry["source_url"]
        assert saved["citation"] == entry["citation"]
        assert saved["tags"] == entry["tags"] and saved["category"] == "舌象研究文献"
        assert created["upload_status"] == 200
    posts = [r for r in import_api.requests if r["method"] == "POST" and r["path"].endswith("/docs/upload")]
    assert len(posts) == 8
    assert all(r["content_type"].startswith("multipart/form-data;") for r in posts)

    second = run_import()
    assert second["created_count"] == 0 and second["skipped_count"] == 8
    assert len(import_api.kb.list_docs(limit=100)) == 8
    assert len([r for r in import_api.requests if r["method"] == "POST" and r["path"].endswith("/docs/upload")]) == 8
    assert import_api.login_calls == 2


@pytest.mark.parametrize("missing", ["upload_route", "source_type", "source_url", "citation"])
def test_old_openapi_preflight_rejects_before_login_or_any_write(import_api, missing):
    definition = copy.deepcopy(import_api.app.openapi())
    path = "/api/v1/knowledge/docs/upload"
    if missing == "upload_route":
        definition["paths"].pop(path)
    else:
        schema = definition["paths"][path]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
        if "$ref" in schema:
            schema = definition["components"]["schemas"][schema["$ref"].rsplit("/", 1)[1]]
        schema["properties"].pop(missing)
    import_api.app.openapi = lambda: definition
    with pytest.raises(RuntimeError, match="重启"):
        run_import()
    assert import_api.kb.list_docs() == []
    assert import_api.login_calls == 0
    assert [r["path"] for r in import_api.requests] == ["/openapi.json"]


def test_login_failure_does_not_write_documents(import_api):
    with pytest.raises(httpx.HTTPStatusError) as failed:
        run_import(password="incorrect-test-password")
    assert failed.value.response.status_code == 401
    assert import_api.login_calls == 1
    assert import_api.kb.list_docs() == []
    assert not any(r["path"].endswith("/docs/upload") for r in import_api.requests)
