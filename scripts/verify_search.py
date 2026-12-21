# -*- coding: utf-8 -*-
"""
知识库检索验证脚本

建立固定检索验收集，验证真实存在的短语能被检索到，
并加入负例（不存在的短语）确保检索不会返回误命中。

通过 API: GET /api/v1/knowledge/search?q=xxx
"""
import argparse
import json
import sys
import time
from pathlib import Path

import httpx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# 固定检索验收集：真实存在的短语 + 预期命中的书籍
POSITIVE_CASES = [
    # 敖氏伤寒金镜录
    {"query": "舌色", "expected_in_title": ["敖氏伤寒金镜录"], "desc": "舌诊核心术语"},
    {"query": "舌苔", "expected_in_title": ["敖氏伤寒金镜录"], "desc": "舌诊核心术语"},
    {"query": "辨舌", "expected_in_title": ["敖氏伤寒金镜录"], "desc": "舌诊核心术语"},
    # 望诊遵经
    {"query": "望诊", "expected_in_title": ["望诊遵经"], "desc": "望诊术语"},
    {"query": "面色", "expected_in_title": ["望诊遵经"], "desc": "面色术语"},
    {"query": "五色", "expected_in_title": ["望诊遵经"], "desc": "五色主病"},
    # 伤寒论
    {"query": "太阳病", "expected_in_title": ["伤寒论"], "desc": "六经辨证"},
    {"query": "桂枝汤", "expected_in_title": ["伤寒论"], "desc": "经方"},
    # 黄帝内经·素问
    {"query": "阴阳", "expected_in_title": ["黄帝内经"], "desc": "阴阳理论"},
    {"query": "脏腑", "expected_in_title": ["黄帝内经"], "desc": "脏腑理论"},
    # 本草纲目
    {"query": "李时珍", "expected_in_title": ["本草纲目"], "desc": "作者"},
    {"query": "本草", "expected_in_title": ["本草纲目", "神农本草经"], "desc": "本草类"},
    # 金匮要略
    {"query": "胸痹", "expected_in_title": ["金匮要略"], "desc": "胸痹证"},
    {"query": "方剂", "expected_in_title": ["金匮要略"], "desc": "方剂"},
    # 食疗本草
    {"query": "食疗", "expected_in_title": ["食疗本草", "随息居饮食谱"], "desc": "食疗"},
    {"query": "食治", "expected_in_title": ["食疗本草"], "desc": "食治术语"},
]

# 负例：不存在的短语，预期返回空结果或不含特定书籍
NEGATIVE_CASES = [
    {"query": "量子力学薛定谔方程", "expected_empty": True, "desc": "不存在的现代物理术语"},
    {"query": "区块链智能合约", "expected_empty": True, "desc": "不存在的计算机术语"},
    {"query": "新冠病毒mRNA疫苗", "expected_empty": True, "desc": "不存在的现代医学术语"},
]


def login(client: httpx.Client, username: str, password: str) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": username, "password": password},
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"登录失败: {data.get('message')}")
    return data["data"]["token"]


def search(client: httpx.Client, query: str, limit: int = 20) -> dict:
    """执行搜索并计时"""
    start = time.perf_counter()
    resp = client.get("/api/v1/knowledge/search", params={"q": query, "limit": limit})
    elapsed_ms = (time.perf_counter() - start) * 1000
    resp.raise_for_status()
    payload = resp.json()
    return {
        "query": query,
        "results": payload.get("data", []),
        "elapsed_ms": round(elapsed_ms, 2),
    }


def verify_positive(client: httpx.Client, case: dict) -> dict:
    """验证正例：预期短语能命中预期书籍"""
    result = search(client, case["query"])
    found_titles = [r["title"] for r in result["results"]]
    # 检查预期书籍是否出现在结果中（标题包含预期关键词）
    expected_keywords = case["expected_in_title"]
    matched_expected = []
    for keyword in expected_keywords:
        for title in found_titles:
            if keyword in title:
                matched_expected.append(title)
                break

    passed = len(matched_expected) == len(expected_keywords)
    return {
        "type": "positive",
        "query": case["query"],
        "desc": case["desc"],
        "expected_in_title": expected_keywords,
        "actual_titles": found_titles,
        "matched": matched_expected,
        "elapsed_ms": result["elapsed_ms"],
        "passed": passed,
        "result_count": len(result["results"]),
    }


def verify_negative(client: httpx.Client, case: dict) -> dict:
    """验证负例：不存在的短语应返回空结果"""
    result = search(client, case["query"])
    found_titles = [r["title"] for r in result["results"]]
    passed = len(result["results"]) == 0 if case.get("expected_empty") else True
    return {
        "type": "negative",
        "query": case["query"],
        "desc": case["desc"],
        "expected_empty": case.get("expected_empty", False),
        "actual_titles": found_titles,
        "elapsed_ms": result["elapsed_ms"],
        "passed": passed,
        "result_count": len(result["results"]),
    }


def run_verification(api_origin: str, username: str, password: str) -> dict:
    """运行全部检索验证"""
    report = {
        "api_origin": api_origin,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "positive_cases": [],
        "negative_cases": [],
        "summary": {},
    }

    with httpx.Client(base_url=api_origin.rstrip("/"), timeout=30) as client:
        token = login(client, username, password)
        client.headers["Authorization"] = f"Bearer {token}"

        print("=== 正例验证（真实存在的短语）===")
        for case in POSITIVE_CASES:
            result = verify_positive(client, case)
            report["positive_cases"].append(result)
            status = "✓通过" if result["passed"] else "✗失败"
            print(f"  {status} [{result['elapsed_ms']}ms] '{case['query']}' "
                  f"预期命中{expected_short(case['expected_in_title'])} "
                  f"实际{len(result['actual_titles'])}条")

        print("\n=== 负例验证（不存在的短语）===")
        for case in NEGATIVE_CASES:
            result = verify_negative(client, case)
            report["negative_cases"].append(result)
            status = "✓通过" if result["passed"] else "✗失败"
            print(f"  {status} [{result['elapsed_ms']}ms] '{case['query']}' "
                  f"实际{len(result['actual_titles'])}条")

    pos_passed = sum(1 for c in report["positive_cases"] if c["passed"])
    neg_passed = sum(1 for c in report["negative_cases"] if c["passed"])
    report["summary"] = {
        "positive_total": len(POSITIVE_CASES),
        "positive_passed": pos_passed,
        "negative_total": len(NEGATIVE_CASES),
        "negative_passed": neg_passed,
        "all_passed": pos_passed == len(POSITIVE_CASES) and neg_passed == len(NEGATIVE_CASES),
    }
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    return report


def expected_short(keywords: list[str]) -> str:
    return "/".join(keywords)


def main():
    parser = argparse.ArgumentParser(description="知识库检索验证")
    parser.add_argument("--api-origin", default="http://127.0.0.1:8000")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="")
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / f"search_verification_{time.strftime('%Y%m%d_%H%M%S')}.json",
    )
    args = parser.parse_args()

    if not args.password:
        print("错误：请通过 --password 提供管理员密码", file=sys.stderr)
        sys.exit(1)

    try:
        report = run_verification(args.api_origin, args.username, args.password)
    except (httpx.HTTPError, RuntimeError) as exc:
        print(f"验证失败: {exc}", file=sys.stderr)
        sys.exit(1)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"\n验证完成: 正例 {s['positive_passed']}/{s['positive_total']}，"
          f"负例 {s['negative_passed']}/{s['negative_total']}，"
          f"全部通过: {s['all_passed']}")
    print(f"报告: {args.output}")

    if not s["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()