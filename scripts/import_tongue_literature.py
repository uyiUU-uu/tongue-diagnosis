"""Import the curated research summaries through the authenticated TXT endpoint."""

import argparse
import json
import os
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE = PROJECT_ROOT / "knowledge" / "literature"


def import_documents(origin: str, username: str, password: str) -> dict:
    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    report = {"api_origin": origin, "prepared_on": manifest["prepared_on"],
              "scope": manifest["scope"], "created": [], "skipped": []}
    with httpx.Client(base_url=origin.rstrip("/"), timeout=30) as client:
        api = client.get("/openapi.json")
        api.raise_for_status()
        definition = api.json()
        route = definition.get("paths", {}).get("/api/v1/knowledge/docs/upload", {}).get("post")
        if not route:
            raise RuntimeError("当前服务没有 TXT 上传接口，请重启项目服务后再导入")
        schema = route["requestBody"]["content"]["multipart/form-data"]["schema"]
        if "$ref" in schema:
            schema = definition["components"]["schemas"][schema["$ref"].rsplit("/", 1)[1]]
        if not {"source_type", "source_url", "citation"}.issubset(schema.get("properties", {})):
            raise RuntimeError("当前服务尚未加载文献来源字段，请重启项目服务后再导入")

        login = client.post("/api/v1/auth/login", json={"username": username, "password": password})
        login.raise_for_status()
        client.headers["Authorization"] = "Bearer " + login.json()["data"]["token"]

        for entry in manifest["documents"]:
            path = (BUNDLE / entry["file"]).resolve()
            path.relative_to(BUNDLE.resolve())
            content = path.read_bytes()
            identifier = "PMID: " + entry["pmid"] if entry.get("pmid") else "DOI: " + entry["doi"]
            found = client.get("/api/v1/knowledge/search", params={"q": identifier, "limit": 100})
            found.raise_for_status()
            existing = [doc for doc in found.json()["data"]
                        if identifier in (doc.get("content") or "")
                        or doc.get("source_url") == entry["source_url"]]
            if existing:
                report["skipped"].append({"id": existing[0]["id"], "title": entry["title"],
                                          "identifier": identifier, "reason": "reference_already_exists"})
                continue

            response = client.post("/api/v1/knowledge/docs/upload", data={
                "title": entry["title"], "category": "舌象研究文献",
                "tags": entry["tags"], "source_type": "literature_summary",
                "source_url": entry["source_url"], "citation": entry["citation"],
            }, files={"file": (path.name, content, "text/plain")})
            if response.status_code != 200:
                raise RuntimeError(f"{path.name} 上传失败，HTTP {response.status_code}: {response.text[:500]}")
            payload = response.json()
            if payload.get("code") != 0:
                raise RuntimeError(f"{path.name} 未成功入库")
            doc_id = payload["data"]["id"]
            saved_response = client.get(f"/api/v1/knowledge/docs/{doc_id}")
            saved_response.raise_for_status()
            saved = saved_response.json()["data"]
            expected = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
            if (saved["content"] != expected or saved["source_url"] != entry["source_url"]
                    or saved["citation"] != entry["citation"]):
                raise RuntimeError(f"已入库文档 {doc_id} 的正文或出处未完整保存，请检查服务版本")
            report["created"].append({"id": doc_id, "title": saved["title"],
                                      "filename": path.name, "identifier": identifier,
                                      "source_url": saved["source_url"], "upload_status": 200})
    report["created_count"] = len(report["created"])
    report["skipped_count"] = len(report["skipped"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-origin", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password-env", default="TONGUE_IMPORT_PASSWORD")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs" / "knowledge_import_20261009.json")
    args = parser.parse_args()
    password = os.environ.get(args.password_env)
    if not password:
        parser.error(f"请将登录密码放入环境变量 {args.password_env}")
    try:
        report = import_documents(args.api_origin, args.username, password)
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"导入失败：{exc}\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已上传 {report['created_count']} 篇，已有文献跳过 {report['skipped_count']} 篇；报告：{args.output}")


if __name__ == "__main__":
    main()
