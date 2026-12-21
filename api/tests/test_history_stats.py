"""History totals are scoped, unpaginated and do not hide rejected attempts."""
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.config import settings
from api.routers import profile
from api.services import auth, database as db
from api.services.db import connection


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.setattr(connection, "DB_PATH", tmp_path / "statistics.db")
    monkeypatch.setattr(connection, "_schema_ready", False)
    db.init_db()
    member = db.add_member("stats-a", account_id=10)["id"]
    archived = db.add_member("stats-archived", account_id=10)["id"]
    foreign = db.add_member("stats-other-account", account_id=20)["id"]
    db.delete_member(archived)
    actor = {"id": 10, "username": "stats-test", "role": "user"}
    app = FastAPI()
    app.include_router(profile.router)
    app.dependency_overrides[auth.get_current_user] = lambda: actor
    return SimpleNamespace(client=TestClient(app), app=app, actor=actor,
                           member=member, archived=archived, foreign=foreign)


def insert_rows(member_id, count, *, date="2026-01-01 12:00:00", rejected=False,
                constitution="reference"):
    with connection.conn_ctx() as conn:
        conn.executemany("""
            INSERT INTO history (member_id, created_at, constitution, rejected)
            VALUES (?, ?, ?, ?)
        """, [(member_id, date, constitution, int(rejected))] * count)


def test_stats_exceed_list_limit_and_latest_rejected_is_explicit(context):
    ctx = context
    insert_rows(ctx.member, 501)
    insert_rows(ctx.member, 1, date="2026-02-01 12:00:00", rejected=True,
                constitution="old rejected inference must not appear as a conclusion")
    response = ctx.client.get(f"/api/v1/history/stats?member_id={ctx.member}")
    assert response.status_code == 200  # /stats must not match /{history_id}.
    stats = response.json()["data"]
    assert stats["scope"] == "member" and stats["member_id"] == ctx.member
    assert stats["total_records"] == 502
    assert stats["usable_records"] == 501 and stats["rejected_records"] == 1
    assert stats["latest_record"]["rejected"] is True
    assert stats["latest_record"]["created_at"] == "2026-02-01 12:00:00"
    assert stats["latest_record"]["constitution"] == ""
    assert len(ctx.client.get(f"/api/v1/history?limit=500&member_id={ctx.member}").json()["data"]) == 500


def test_account_statistics_include_archived_but_exclude_other_accounts(context):
    ctx = context
    insert_rows(ctx.member, 2)
    insert_rows(ctx.archived, 3, date="2026-03-01 12:00:00")
    insert_rows(ctx.foreign, 20, date="2026-12-01 12:00:00")
    stats = ctx.client.get("/api/v1/history/stats").json()["data"]
    assert stats["total_records"] == 5
    assert stats["latest_record"]["member_id"] == ctx.archived
    assert stats["latest_record"]["member_name"] == "stats-archived"
    assert stats["scope"] == "account" and stats["includes_archived_members"] is True
    assert ctx.client.get(f"/api/v1/history/stats?member_id={ctx.archived}").json()["data"]["total_records"] == 3
    assert ctx.client.get(f"/api/v1/history/stats?member_id={ctx.foreign}").status_code == 404
    assert ctx.client.get("/api/v1/history/stats?member_id=0").status_code == 422


def test_empty_account_does_not_fall_through_to_global_history(context):
    insert_rows(context.foreign, 5)
    context.actor["id"] = 99
    stats = context.client.get("/api/v1/history/stats").json()["data"]
    assert stats["total_records"] == stats["usable_records"] == stats["rejected_records"] == 0
    assert stats["latest_record"] is None
    assert db.get_history_stats(member_ids=[]) == {
        "total_records": 0, "usable_records": 0, "rejected_records": 0,
        "latest_record": None,
    }


def test_stats_require_authentication(context, monkeypatch):
    context.app.dependency_overrides.clear()
    monkeypatch.setattr(settings, "auth_enabled", True)
    assert context.client.get("/api/v1/history/stats").status_code == 401


def test_latest_ties_are_ordered_by_record_identity(context):
    insert_rows(context.member, 1, constitution="first")
    insert_rows(context.member, 1, constitution="second")
    assert db.get_history_stats(member_id=context.member)["latest_record"]["constitution"] == "second"
