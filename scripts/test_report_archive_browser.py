"""Exercise report selection and archived history with synthetic HTTP and WS only."""
import json
import mimetypes
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/interaction_flow2_20261030/browser"
ORIGIN = "http://report-flow.test"
MEMBERS = [
    {"id": 1, "name": "演示甲", "is_active": 1, "record_count": 3},
    {"id": 2, "name": "演示乙", "is_active": 1, "record_count": 1},
    {"id": 3, "name": "归档丙", "is_active": 0, "record_count": 1},
    {"id": 4, "name": "归档空记录", "is_active": 0, "record_count": 0},
]


def record(history_id, member_id, date, *, rejected=False):
    return {
        "id": history_id, "history_id": history_id, "member_id": member_id,
        "created_at": date, "rejected": rejected, "constitution": "旧结论不应显示" if rejected else "合成观察",
        "suggestion": "信息不足，请重拍" if rejected else "仅用于交互检查",
        **{task + "_name": "旧特征不应显示" if rejected else "合成特征" for task in ("color", "coated", "crack", "indent")},
        **{task + "_conf": .8 for task in ("color", "coated", "crack", "indent")},
        "health_report": {"constitution": {"type": "旧结论不应显示" if rejected else "合成观察"},
                          "diet_advice": "旧饮食不应显示" if rejected else "合成说明"},
    }


RECORDS = {
    11: record(11, 1, "2026-09-01 10:11:12"),
    12: record(12, 1, "2026-10-29 10:11:12"),
    13: record(13, 1, "2026-10-30 10:11:12", rejected=True),
    20: record(20, 2, "2026-10-28 10:11:12"),
    31: record(31, 3, "2026-08-01 10:11:12", rejected=True),
}


class SyntheticApp:
    def __init__(self):
        self.contexts = []
        self.messages = []
        self.requests = []
        self.invalidate_next = False

    def http(self, route):
        url = urlparse(route.request.url)
        self.requests.append(url.path + "?" + url.query)
        if url.netloc != "report-flow.test":
            return route.abort()
        pages = {"/": "desktop.html", "/mobile": "app.html", "/history": "history.html", "/family": "family.html", "/auth.js": "auth.js"}
        local = ROOT / "web" / pages.get(url.path, url.path.lstrip("/"))
        if url.path in pages or url.path.startswith("/static/"):
            if local.is_file():
                return route.fulfill(body=local.read_bytes(), content_type=mimetypes.guess_type(local.name)[0] or "application/octet-stream")
        query = parse_qs(url.query)
        member_id = int(query.get("member_id", [1])[0])
        rows = sorted((r for r in RECORDS.values() if r["member_id"] == member_id), key=lambda r: r["id"], reverse=True)
        data = []
        if url.path == "/api/v1/members":
            data = MEMBERS if query.get("include_inactive") == ["true"] else MEMBERS[:2]
        elif url.path == "/api/v1/history":
            data = rows
        elif url.path == "/api/v1/history/stats":
            account = "member_id" not in query
            counted = list(RECORDS.values()) if account else rows
            latest = max(counted, key=lambda r: r["created_at"]) if counted else None
            data = {"scope": "account" if account else "member", "member_id": None if account else member_id,
                    "total_records": len(counted), "usable_records": sum(not r["rejected"] for r in counted),
                    "rejected_records": sum(bool(r["rejected"]) for r in counted), "latest_record": latest,
                    "includes_archived_members": account}
        elif url.path.startswith("/api/v1/history/"):
            found = RECORDS.get(int(url.path.rsplit("/", 1)[1]))
            if not found:
                return route.fulfill(status=404, json={"code": 404, "message": "记录不存在", "data": None})
            data = found
        elif url.path == "/api/v1/auth/consent/status":
            data = {"has_consent": True, "require_user_consent": False, "version": "1.0"}
        elif url.path == "/api/v1/auth/me":
            data = {"username": "fixture", "nickname": "演示账号", "role": "user"}
        elif url.path == "/api/v1/health":
            data = {"ready": True, "models_loaded": True, "device": "fixture", "checks": {}, "llm_available": False}
        return route.fulfill(json={"code": 0, "message": "ok", "data": data})

    def websocket(self, ws):
        selected = {"member_id": 1, "history_id": None}

        def receive(message):
            payload = json.loads(message)
            if payload.get("type") == "context":
                context = payload["data"]
                self.contexts.append(context)
                mid = context.get("member_id", 1)
                history_id = (context.get("diagnosis") or {}).get("history_id")
                if history_id is None:
                    history_id = 12 if mid == 1 else 20
                chosen = RECORDS[history_id]
                selected.update(member_id=mid, history_id=history_id)
                ws.send(json.dumps({"type": "context_updated", "data": {
                    "member_id": mid, "member_name": next(m["name"] for m in MEMBERS if m["id"] == mid),
                    "history_id": history_id, "created_at": chosen["created_at"], "rejected": chosen["rejected"]}}))
            elif payload.get("message"):
                self.messages.append(dict(selected))
                if self.invalidate_next:
                    self.invalidate_next = False
                    ws.send(json.dumps({"type": "error", "content": "诊断记录不存在", "context_invalid": True}))
                    ws.send(json.dumps({"type": "done"}))
                    return
                ws.send(json.dumps({"type": "start"}))
                ws.send(json.dumps({"type": "token", "content": "合成回答，报告 #" + str(selected["history_id"])}))
                ws.send(json.dumps({"type": "done"}))
        ws.on_message(receive)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        for variant, path, width in (("desktop", "/", 1366), ("mobile", "/mobile", 390)):
            context = browser.new_context(viewport={"width": width, "height": 900 if width > 400 else 844})
            context.add_init_script("localStorage.setItem('tongue_token','e30.eyJyb2xlIjoidXNlciJ9.fixture');sessionStorage.setItem('currentMemberId','1');sessionStorage.setItem('splashShown','1');")
            app = SyntheticApp()
            context.route("**/*", app.http)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route_web_socket("**/api/v1/chat/ws*", app.websocket)
            page.goto(ORIGIN + path, wait_until="networkidle")
            page.wait_for_function("document.getElementById('memberSelect').value === '1'")

            def consult(history_id):
                page.evaluate("switchTab('history')")
                page.evaluate("showDetail(" + str(history_id) + ")")
                page.locator('[data-history-consult="' + str(history_id) + '"]').click()
                expect(page.locator("#chatReportBindingText")).to_contain_text(RECORDS[history_id]["created_at"])
                page.wait_for_function("document.getElementById('chatReportBindingText').textContent.includes('" + RECORDS[history_id]["created_at"] + "')")

            consult(11)
            assert not app.messages, "Opening a report must not automatically send a question"
            page.locator("#chatInput").fill("合成测试问题")
            page.evaluate("sendMessage()")
            expect(page.locator("#chatMessages")).to_contain_text("合成回答，报告 #11")
            assert app.messages[-1] == {"member_id": 1, "history_id": 11}
            consult(12)
            expect(page.locator("#chatMessages")).not_to_contain_text("合成回答，报告 #11")
            app.invalidate_next = True
            page.locator('#chatInput').fill('合成测试：报告已删除')
            page.evaluate('sendMessage()')
            expect(page.locator('#chatReportBindingText')).to_contain_text('未绑定报告')
            message_count = len(app.messages)
            page.locator('#chatInput').fill('失效后不应发送')
            page.evaluate('sendMessage()')
            assert len(app.messages) == message_count
            expect(page.locator('#chatInput')).to_have_value('失效后不应发送')
            consult(13)
            expect(page.locator("#chatReportBindingText")).to_contain_text("信息不足")
            page.screenshot(path=str(OUT / (variant + "_selected_report.png")), full_page=True, animations="disabled")
            page.locator("#chatUseLatestReport").click()
            page.wait_for_function("document.getElementById('chatReportBindingText').textContent.includes('2026-10-29')")
            page.evaluate("switchTab('diagnose')")
            page.locator("#memberSelect").select_option("2")
            expect(page.locator("#chatReportBindingText")).not_to_contain_text("2026-10-30")

            page.evaluate("switchTab('history')")
            page.locator("#archiveHistoryToggle").click()
            page.locator("#archiveHistorySelect").select_option("3")
            page.locator('#archiveHistoryList [data-history-id="31"]').click()
            expect(page.locator("#archiveHistoryDetail")).to_contain_text("信息不足")
            archive_text = page.locator("#archiveHistoryDetail").inner_text()
            assert all(text not in archive_text for text in ("旧结论不应显示", "旧饮食不应显示", "重新拍摄舌照", "围绕本次报告咨询"))
            assert page.evaluate("currentMemberId") == 2
            assert page.evaluate("sessionStorage.getItem('currentMemberId')") == "2"
            assert all(text in ('收起详情', '收起') for text in page.locator('#archiveHistoryDetail button').all_text_contents())
            page.screenshot(path=str(OUT / (variant + "_archived_readonly.png")), full_page=True, animations="disabled")
            page.locator("#archiveHistorySelect").select_option("4")
            expect(page.locator("#archiveHistoryStatus")).to_contain_text("暂无")
            expect(page.locator("#archiveHistoryDetail")).not_to_contain_text("2026-08-01")

            # Archived report links cannot enter consultation or silently select a different report.
            sent_before = len(app.messages)
            page.goto(ORIGIN + path + '?chat_member_id=3&chat_history_id=31', wait_until='networkidle')
            expect(page.locator('#chatReportBindingText')).to_contain_text('未绑定报告')
            assert page.evaluate('window.tongueReportChat.state.blocked')
            page.locator('#chatInput').fill('不应发送的合成问题')
            page.evaluate('sendMessage()')
            assert len(app.messages) == sent_before
            assert not any((c.get('diagnosis') or {}).get('history_id') == 31 for c in app.contexts)

            archive_request_start = len(app.requests)
            page.goto(ORIGIN + '/history?archives=1&archived_member_id=999', wait_until='networkidle')
            expect(page.locator('#archiveHistoryStatus')).to_contain_text('无权查看')
            assert not any(request.startswith('/api/') and 'member_id=999' in request for request in app.requests[archive_request_start:])

            # A standalone historical page hands off identifiers, then the destination rechecks them.
            page.goto(ORIGIN + "/history", wait_until="networkidle")
            page.wait_for_function("typeof currentMemberId !== 'undefined' && currentMemberId === 1")
            page.evaluate("showDetail(11)")
            page.locator('[data-history-consult="11"]').click()
            expect(page.locator("#chatReportBindingText")).to_contain_text("2026-09-01")
            assert any('chat_history_id=11' in request for request in app.requests)
            assert any((c.get("diagnosis") or {}).get("history_id") == 11 for c in app.contexts)

            # A valid link to another active member must synchronize every member selector.
            page.goto(ORIGIN + path + '?chat_member_id=2&chat_history_id=20', wait_until='networkidle')
            expect(page.locator('#chatReportBindingText')).to_contain_text('演示乙')
            expect(page.locator('#chatReportBindingText')).to_contain_text('2026-10-28')
            assert page.evaluate('currentMemberId') == 2
            expect(page.locator('#memberSelect')).to_have_value('2')
            for selector in (['historyMemberSelect', 'profileMemberSelect'] if variant == 'desktop' else ['memberSelectHistory', 'memberSelectProfile']):
                expect(page.locator('#' + selector)).to_have_value('2')
            assert not errors, errors
            results.append({"page": variant, "checks": ["exact report sent", "no automatic question", "report switch clears conversation", "invalidated binding blocks messages", "rejected binding", "return to latest", "member switch", "archived read only", "archive empty state", "denied links remain blocked", "standalone report handoff", "cross-member handoff synchronizes selectors", "no page errors"]})
            context.close()
        browser.close()
    (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
