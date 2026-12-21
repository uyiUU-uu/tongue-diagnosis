# -*- coding: utf-8 -*-
"""
批量导入中医古籍正文到知识库

从 C:\\Users\\31553\\Desktop\\中医古籍原文\\ 读取 17 个正文文件，
通过 API 上传到知识库。外台秘要使用清洗副本（已去除 U+0006）。

特性：
    - 通过 admin 登录获取 token，调用 POST /api/v1/knowledge/docs/upload
    - 计算内容 SHA256 用于去重
    - 先搜索检查是否已存在（按标题精确匹配），避免重复导入
    - 重复运行不生成重复文档
    - 汇报每个文件的新增/跳过/失败状态
    - 两个说明文件（上传填写对照表.txt、文献清单与说明.txt）排除

用法：
    python scripts/import_classics.py --api-origin http://127.0.0.1:8000 --username admin --password AdminReset2026!
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(r"C:\Users\31553\Desktop\中医古籍原文")
PREPARED_DIR = PROJECT_ROOT / "local_data" / "prepared_classics"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# 排除的说明文件
EXCLUDE_FILES = {"上传填写对照表.txt", "文献清单与说明.txt"}

# 17 个正文文件的元数据（文件名 → 标题/分类/标签）
CLASSICS_MANIFEST = [
    {
        "file": "黄帝内经·素问.txt",
        "title": "黄帝内经·素问（先秦传世本）",
        "category": "经典理论",
        "tags": "内经,素问,阴阳,脏腑,经络,病机,中医基础,五运六气",
    },
    {
        "file": "灵枢经.txt",
        "title": "灵枢经（先秦传世本）",
        "category": "经典理论",
        "tags": "灵枢,经络,针灸,腧穴,脏腑,中医基础",
    },
    {
        "file": "难经.txt",
        "title": "难经（战国·扁鹊 托名）",
        "category": "经典理论",
        "tags": "难经,脉诊,经络,脏腑,命门,三焦,八十一难",
    },
    {
        "file": "伤寒论.txt",
        "title": "伤寒论（东汉·张仲景）",
        "category": "经典理论",
        "tags": "伤寒论,六经辨证,张仲景,外感,经方,太阳阳明少阳太阴少阴厥阴",
    },
    {
        "file": "金匮要略.txt",
        "title": "金匮要略（东汉·张仲景）",
        "category": "经典理论",
        "tags": "金匮要略,张仲景,杂病,脏腑,方剂,痉湿暍,胸痹",
    },
    {
        "file": "敖氏伤寒金镜录.txt",
        "title": "敖氏伤寒金镜录（元·杜本，36舌全）",
        "category": "舌诊",
        "tags": "金镜录,舌诊,舌苔,舌色,36舌,伤寒,杜本,辨舌",
    },
    {
        "file": "望诊遵经.txt",
        "title": "望诊遵经（清·汪宏，五色面诊）",
        "category": "望诊",
        "tags": "望诊遵经,望诊,面色,五色主病,面诊,舌诊,汪宏,望法提纲",
    },
    {
        "file": "小儿药证直诀.txt",
        "title": "小儿药证直诀（宋·钱乙）",
        "category": "儿科",
        "tags": "小儿药证直诀,钱乙,儿科,面上证,五脏辨证,惊风,痘疹",
    },
    {
        "file": "神农本草经.txt",
        "title": "神农本草经（清·孙星衍辑本）",
        "category": "本草中药",
        "tags": "神农本草经,本草,中药,性味,上品,中品,下品,药性",
    },
    {
        "file": "本草纲目（第1分册）.txt",
        "title": "本草纲目·第1分册（明·李时珍）",
        "category": "本草中药",
        "tags": "本草纲目,李时珍,本草,药物,序例,金石部",
    },
    {
        "file": "本草纲目（第2分册）.txt",
        "title": "本草纲目·第2分册（明·李时珍）",
        "category": "本草中药",
        "tags": "本草纲目,李时珍,本草,草部,谷部,菜部,果部",
    },
    {
        "file": "本草纲目（第3分册）.txt",
        "title": "本草纲目·第3分册（明·李时珍）",
        "category": "本草中药",
        "tags": "本草纲目,李时珍,本草,木部,虫鳞介禽兽人部",
    },
    {
        "file": "太平惠民和剂局方.txt",
        "title": "太平惠民和剂局方（宋·官修）",
        "category": "方书方剂",
        "tags": "和剂局方,局方,成药,方剂,官修,丸散膏丹",
    },
    {
        "file": "外台秘要.txt",
        "title": "外台秘要（唐·王焘）",
        "category": "方书方剂",
        "tags": "外台秘要,王焘,方书,方剂,病证,历代方论",
        "use_cleaned": True,  # 使用清洗副本
    },
    {
        "file": "千金翼方.txt",
        "title": "千金翼方（唐·孙思邈）",
        "category": "方书方剂",
        "tags": "千金翼方,孙思邈,方剂,养生,妇科,补益",
    },
    {
        "file": "食疗本草.txt",
        "title": "食疗本草（唐·孟诜）",
        "category": "食疗养生",
        "tags": "食疗本草,孟诜,食疗,饮食,食物性味,食治",
    },
    {
        "file": "饮膳正要.txt",
        "title": "饮膳正要（元·忽思慧）",
        "category": "食疗养生",
        "tags": "饮膳正要,忽思慧,药膳,饮食,营养,食疗",
    },
]


def content_sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def login(client: httpx.Client, username: str, password: str) -> str:
    """登录并返回 token"""
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"登录失败: {data.get('message')}")
    return data["data"]["token"]


def find_existing_doc(client: httpx.Client, title: str) -> dict | None:
    """按标题搜索是否已存在同名文档"""
    resp = client.get("/api/v1/knowledge/search", params={"q": title, "limit": 50})
    resp.raise_for_status()
    docs = resp.json().get("data", [])
    for doc in docs:
        if doc.get("title") == title:
            return doc
    return None


def upload_doc(client: httpx.Client, filename: str, content: bytes, title: str,
               category: str, tags: str) -> dict:
    """上传文档，返回响应数据"""
    resp = client.post(
        "/api/v1/knowledge/docs/upload",
        data={
            "title": title,
            "category": category,
            "tags": tags,
            "source_type": "classic_text",
        },
        files={"file": (filename, content, "text/plain")},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"上传失败: {payload.get('message', payload)}")
    return payload["data"]


def import_classics(api_origin: str, username: str, password: str) -> dict:
    """批量导入古籍"""
    report = {
        "api_origin": api_origin,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "created": [],
        "skipped": [],
        "failed": [],
        "summary": {},
    }

    with httpx.Client(base_url=api_origin.rstrip("/"), timeout=120) as client:
        # 登录
        token = login(client, username, password)
        client.headers["Authorization"] = f"Bearer {token}"

        for entry in CLASSICS_MANIFEST:
            filename = entry["file"]
            title = entry["title"]
            category = entry["category"]
            tags = entry["tags"]

            # 选择源文件：外台秘要使用清洗副本
            if entry.get("use_cleaned"):
                src_path = PREPARED_DIR / filename
                if not src_path.exists():
                    report["failed"].append({
                        "file": filename,
                        "title": title,
                        "reason": f"清洗副本不存在: {src_path}",
                    })
                    continue
            else:
                src_path = SRC_DIR / filename
                if not src_path.exists():
                    report["failed"].append({
                        "file": filename,
                        "title": title,
                        "reason": f"源文件不存在: {src_path}",
                    })
                    continue

            raw = src_path.read_bytes()
            sha = content_sha256(raw)

            # 去重检查：按标题搜索
            existing = find_existing_doc(client, title)
            if existing:
                report["skipped"].append({
                    "file": filename,
                    "title": title,
                    "id": existing["id"],
                    "reason": "title_already_exists",
                    "existing_sha256": sha,
                })
                print(f"  跳过: {title} (已存在 id={existing['id']})")
                continue

            # 上传
            try:
                result = upload_doc(client, filename, raw, title, category, tags)
                report["created"].append({
                    "file": filename,
                    "title": title,
                    "id": result["id"],
                    "category": category,
                    "tags": tags,
                    "size": len(raw),
                    "sha256": sha,
                    "encoding": result.get("encoding", ""),
                })
                print(f"  新增: {title} (id={result['id']}, {len(raw)}字节)")
            except Exception as exc:
                report["failed"].append({
                    "file": filename,
                    "title": title,
                    "reason": str(exc),
                })
                print(f"  失败: {title} ({exc})")

    report["summary"] = {
        "created_count": len(report["created"]),
        "skipped_count": len(report["skipped"]),
        "failed_count": len(report["failed"]),
        "total": len(CLASSICS_MANIFEST),
    }
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return report


def main():
    parser = argparse.ArgumentParser(description="批量导入中医古籍正文到知识库")
    parser.add_argument("--api-origin", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / f"classics_import_{time.strftime('%Y%m%d_%H%M%S')}.json",
    )
    args = parser.parse_args()

    if not args.password:
        print("错误：请通过 --password 提供管理员密码", file=sys.stderr)
        sys.exit(1)

    print(f"开始导入古籍到 {args.api_origin}")
    try:
        report = import_classics(args.api_origin, args.username, args.password)
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"导入失败: {exc}", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"\n导入完成: 新增 {s['created_count']}，跳过 {s['skipped_count']}，失败 {s['failed_count']}，共 {s['total']}")
    print(f"报告: {args.output}")


if __name__ == "__main__":
    main()