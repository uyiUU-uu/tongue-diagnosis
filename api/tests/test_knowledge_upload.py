"""TXT 直传使用独立临时知识库，覆盖编码、读取/搜索和原 JSON 接口。"""
import codecs

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.config import settings
from api.routers import knowledge
from api.services import auth
from api.services.knowledge_base import KnowledgeBase


MAX_TXT_BYTES = 5 * 1024 * 1024
DOCUMENT = "合成舌象文献测试。\n白苔条目用于验证知识库检索。"


@pytest.fixture
def knowledge_client(tmp_path, monkeypatch):
    # 构造函数不访问数据库，先替换路径，再建表。
    temporary_kb = KnowledgeBase()
    temporary_kb.db_path = str(tmp_path / "test_knowledge.db")
    temporary_kb.init_table()
    monkeypatch.setattr(knowledge, "kb", temporary_kb)
    monkeypatch.setattr(settings, "auth_enabled", True)
    monkeypatch.setattr(settings, "secret_key", "synthetic-knowledge-upload-secret-" * 2)
    token = auth.create_token(91, "test_knowledge_user", role="admin")
    app = FastAPI()
    app.include_router(knowledge.router)
    with TestClient(app) as client:
        yield client, {"Authorization": "Bearer " + token}, temporary_kb


def upload(context, content, filename="舌象文献.txt", metadata=None, headers=None):
    client, authorized, _ = context
    return client.post(
        "/api/v1/knowledge/docs/upload",
        headers=authorized if headers is None else headers,
        data=metadata or {},
        files={"file": (filename, content, "text/plain")},
    )


ENCODED_DOCUMENTS = [
    pytest.param(DOCUMENT.encode("utf-8"), "utf-8", id="utf8"),
    pytest.param(DOCUMENT.encode("utf-8-sig"), "utf-8-sig", id="utf8-bom"),
    pytest.param(DOCUMENT.encode("gb18030"), "gb18030", id="gb18030"),
    pytest.param(codecs.BOM_UTF16_LE + DOCUMENT.encode("utf-16-le"), "utf-16", id="utf16-le-bom"),
    pytest.param(codecs.BOM_UTF16_BE + DOCUMENT.encode("utf-16-be"), "utf-16", id="utf16-be-bom"),
    pytest.param(codecs.BOM_UTF32_LE + DOCUMENT.encode("utf-32-le"), "utf-32", id="utf32-le-bom"),
    pytest.param(codecs.BOM_UTF32_BE + DOCUMENT.encode("utf-32-be"), "utf-32", id="utf32-be-bom"),
]


@pytest.mark.parametrize("content,encoding", ENCODED_DOCUMENTS)
def test_upload_encodings_persist_and_can_be_read_and_searched(knowledge_client, content, encoding):
    client, headers, temporary_kb = knowledge_client
    response = upload(knowledge_client, content,
                      metadata={"title": "合成知识条目", "category": "test_category", "tags": "白苔,测试"})
    assert response.status_code == 200, response.text
    assert response.json()["code"] == 0
    assert response.json()["data"]["encoding"] == encoding
    assert response.json()["data"]["size"] == len(content)
    doc_id = response.json()["data"]["id"]
    saved = client.get(f"/api/v1/knowledge/docs/{doc_id}", headers=headers).json()["data"]
    assert saved["content"] == DOCUMENT
    assert saved["title"] == "合成知识条目"
    assert saved["category"] == "test_category" and saved["tags"] == "白苔,测试"
    assert saved["source_type"] == "txt"
    assert "\ufeff" not in saved["content"]
    search = client.get("/api/v1/knowledge/search", headers=headers, params={"q": "白苔条目"})
    assert search.status_code == 200
    assert any(doc["id"] == doc_id for doc in search.json()["data"])
    assert temporary_kb.get_doc(doc_id)["content"] == DOCUMENT


@pytest.mark.parametrize("filename", ["舌象文献.txt", "舌象文献.TXT", "舌象文献.TxT"])
@pytest.mark.parametrize("title", [None, "", "   "])
def test_blank_title_uses_filename_and_extension_is_case_insensitive(knowledge_client, filename, title):
    _, _, temporary_kb = knowledge_client
    metadata = {} if title is None else {"title": title}
    response = upload(knowledge_client, DOCUMENT.encode(), filename, metadata)
    assert response.status_code == 200, response.text
    saved = temporary_kb.get_doc(response.json()["data"]["id"])
    assert saved["title"] == "舌象文献"
    assert saved["category"] == "general" and saved["tags"] == ""


def test_upload_requires_login_and_does_not_create_a_document(knowledge_client):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), headers={})
    assert response.status_code == 401
    assert temporary_kb.list_docs() == []


def test_upload_larger_than_five_mib_returns_413_without_saving(knowledge_client):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, b"a" * (MAX_TXT_BYTES + 1))
    assert response.status_code == 413, response.text
    assert temporary_kb.list_docs() == []


def test_five_mib_text_is_accepted_at_size_boundary(knowledge_client):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, b"a" * MAX_TXT_BYTES)
    assert response.status_code == 200, response.text
    saved = temporary_kb.get_doc(response.json()["data"]["id"])
    assert len(saved["content"].encode()) == MAX_TXT_BYTES


INVALID_FILES = [
    pytest.param("document.md", DOCUMENT.encode(), id="non-txt-extension"),
    pytest.param("document", DOCUMENT.encode(), id="missing-extension"),
    pytest.param("document.txt", b"", id="empty"),
    pytest.param("document.txt", " \t\r\n\u3000".encode(), id="whitespace-only"),
    pytest.param("document.txt", codecs.BOM_UTF8, id="bom-only"),
    pytest.param("document.txt", b"\xff", id="undecodable"),
    pytest.param("document.txt", codecs.BOM_UTF16_LE + b"A", id="broken-utf16"),
    pytest.param("document.txt", codecs.BOM_UTF32_LE + b"A", id="broken-utf32"),
    pytest.param("document.txt", codecs.BOM_UTF8 + b"\xff", id="broken-utf8-with-bom"),
    pytest.param("document.txt", b"ordinary text\x00binary bytes", id="binary-nul"),
    pytest.param("document.txt", b"ordinary text\x01binary bytes", id="binary-control"),
    pytest.param("document.txt", b"ordinary text\x7fcontrol", id="binary-del"),
]


@pytest.mark.parametrize("filename,content", INVALID_FILES)
def test_invalid_text_returns_422_without_saving(knowledge_client, filename, content):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, content, filename)
    assert response.status_code == 422, response.text
    assert temporary_kb.list_docs() == []


def test_missing_file_returns_422(knowledge_client):
    client, headers, temporary_kb = knowledge_client
    response = client.post("/api/v1/knowledge/docs/upload", headers=headers, data={"title": "无附件"})
    assert response.status_code == 422
    assert temporary_kb.list_docs() == []


def test_original_json_create_and_update_remain_compatible(knowledge_client):
    client, headers, temporary_kb = knowledge_client
    response = client.post("/api/v1/knowledge/docs", headers=headers, json={
        "title": "JSON 创建条目", "content": "原有 JSON 文本内容", "category": "json_test", "tags": "兼容",
    })
    assert response.status_code == 200 and response.json()["code"] == 0
    doc_id = response.json()["data"]["id"]
    response = client.put(f"/api/v1/knowledge/docs/{doc_id}", headers=headers,
                          json={"title": "编辑后的条目", "content": "更新后的 JSON 内容"})
    assert response.status_code == 200 and response.json()["code"] == 0
    saved = temporary_kb.get_doc(doc_id)
    assert saved["title"] == "编辑后的条目" and saved["content"] == "更新后的 JSON 内容"
    assert saved["category"] == "json_test" and saved["tags"] == "兼容"


def test_uploaded_document_can_be_edited_using_original_json_endpoint(knowledge_client):
    client, headers, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode())
    assert response.status_code == 200, response.text
    doc_id = response.json()["data"]["id"]
    response = client.put(f"/api/v1/knowledge/docs/{doc_id}", headers=headers,
                          json={"title": "补充编辑后的 TXT", "content": "补充编辑的测试文献内容"})
    assert response.status_code == 200
    assert temporary_kb.get_doc(doc_id)["content"] == "补充编辑的测试文献内容"


def test_line_endings_are_normalized_and_tabs_preserved(knowledge_client):
    _, _, temporary_kb = knowledge_client
    content = "第一行\r\n第二行\r第三行\n\t第四行"
    response = upload(knowledge_client, content.encode())
    assert response.status_code == 200, response.text
    saved = temporary_kb.get_doc(response.json()["data"]["id"])
    assert saved["content"] == "第一行\n第二行\n第三行\n\t第四行"


@pytest.mark.parametrize("field,limit", [("title", 200), ("category", 100), ("tags", 500)])
def test_metadata_larger_than_limit_is_rejected(knowledge_client, field, limit):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), metadata={field: "a" * (limit + 1)})
    assert response.status_code == 422, response.text
    assert temporary_kb.list_docs() == []


def test_metadata_limits_accept_exact_boundary(knowledge_client):
    _, _, temporary_kb = knowledge_client
    metadata = {"title": "a" * 200, "category": "b" * 100, "tags": "c" * 500}
    response = upload(knowledge_client, DOCUMENT.encode(), metadata=metadata)
    assert response.status_code == 200, response.text
    saved = temporary_kb.get_doc(response.json()["data"]["id"])
    assert all(saved[field] == value for field, value in metadata.items())


def test_browser_octet_stream_mime_is_accepted_for_valid_txt(knowledge_client):
    client, headers, _ = knowledge_client
    response = client.post("/api/v1/knowledge/docs/upload", headers=headers,
                           files={"file": ("browser.txt", DOCUMENT.encode(), "application/octet-stream")})
    assert response.status_code == 200, response.text


def test_txt_upload_preserves_optional_source_metadata(knowledge_client):
    client, headers, temporary_kb = knowledge_client
    metadata = {"source_type": "  literature_summary  ",
                "source_url": "  https://example.org/synthetic-tongue-reference  ",
                "citation": "  合成作者. 舌象测试文献. 测试出版社, 2026.  "}
    response = upload(knowledge_client, DOCUMENT.encode(), metadata=metadata)
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    saved = client.get(f"/api/v1/knowledge/docs/{data['id']}", headers=headers).json()["data"]
    for field, value in metadata.items():
        assert saved[field] == value.strip()
        assert data[field] == value.strip()
    assert temporary_kb.get_doc(data["id"])["source_type"] == "literature_summary"


def test_blank_source_type_keeps_txt_default(knowledge_client):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), metadata={"source_type": "  "})
    assert response.status_code == 200
    assert temporary_kb.get_doc(response.json()["data"]["id"])["source_type"] == "txt"


@pytest.mark.parametrize("field,limit", [("source_type", 100), ("source_url", 2048), ("citation", 4000)])
def test_source_metadata_length_limits_reject_without_saving(knowledge_client, field, limit):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), metadata={field: "a" * (limit + 1)})
    assert response.status_code == 422, response.text
    assert temporary_kb.list_docs() == []


@pytest.mark.parametrize("source_url", ["http://example.org/reference", "https://example.org/reference"])
def test_source_url_accepts_http_and_https(knowledge_client, source_url):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), metadata={"source_url": source_url})
    assert response.status_code == 200, response.text
    assert temporary_kb.get_doc(response.json()["data"]["id"])["source_url"] == source_url


@pytest.mark.parametrize("source_url", ["example.org/reference", "https://", "ftp://example.org/reference"])
def test_source_url_rejects_invalid_or_non_http_links(knowledge_client, source_url):
    _, _, temporary_kb = knowledge_client
    response = upload(knowledge_client, DOCUMENT.encode(), metadata={"source_url": source_url})
    assert response.status_code == 422, response.text
    assert temporary_kb.list_docs() == []
