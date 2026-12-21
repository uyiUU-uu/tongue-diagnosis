# -*- coding: utf-8 -*-
"""
database 模块单测（临时 SQLite 文件隔离，不污染 D:/本地数据库 真实库）

每个测试用独立 tmp 库（fixture 重置 DB_PATH + _schema_ready），
覆盖：members CRUD / 历史往返 / 推理快照+异常自动入池 / 标注流转 /
conn_ctx 事务与回滚 / 异常判定 / 模型版本记录。
"""
import pytest

import api.services.database as db
import api.services.db.connection as _conn


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """每个测试使用独立的临时数据库"""
    db_file = tmp_path / "test_tongue.db"
    # 拆分后连接状态在 api/services/db/connection.py，patch 其模块属性
    monkeypatch.setattr(_conn, "DB_PATH", db_file)
    monkeypatch.setattr(_conn, "_schema_ready", False)  # 强制重建 schema
    db.init_db()
    yield db_file


# ============================================================
#  members
# ============================================================

def test_default_member_exists():
    members = db.get_members()
    assert any(m["id"] == 1 for m in members), "默认成员 id=1 应存在"


def test_members_crud_and_default_protected():
    added = db.add_member("测试成员", age=20, gender="女")
    mid = added["id"]
    assert mid != 1
    # 读回
    assert db.get_member(mid)["name"] == "测试成员"
    # 更新
    db.update_member(mid, name="改名")
    assert db.get_member(mid)["name"] == "改名"
    # 默认成员不可删
    assert db.delete_member(1) is False
    # 归档后列表隐藏，但关联行保留。
    assert db.delete_member(mid) is True
    assert db.get_member(mid)["is_active"] == 0
    assert all(m["id"] != mid for m in db.get_members())


# ============================================================
#  history
# ============================================================

def _make_record(**overrides):
    rec = {
        "member_id": 1, "image_url": "/uploads/t.jpg",
        "color_name": "淡红舌", "color_raw": "red", "color_conf": 0.7,
        "coated_name": "白苔", "coated_raw": "white", "coated_conf": 0.8,
        "crack_name": "无裂纹", "crack_raw": "normal", "crack_conf": 0.9,
        "indent_name": "无齿痕", "indent_raw": "normal", "indent_conf": 0.9,
        "suggestion": "正常", "constitution": "平和", "rejected": False,
    }
    rec.update(overrides)
    return rec


def test_history_roundtrip():
    hid = db.save_history(_make_record())
    detail = db.get_history_detail(hid)
    assert detail["color_raw"] == "red"
    assert detail["rejected"] is False
    assert db.get_history_count() >= 1


# ============================================================
#  推理快照 + 异常自动入池
# ============================================================

def _make_snapshot(**overrides):
    snap = {
        "request_id": "__test__", "member_id": 1, "image_url": "/uploads/t.jpg",
        "color_probs": [0.1, 0.6, 0.3], "coated_probs": [0.2, 0.5, 0.3],
        "crack_probs": [0.3, 0.7], "indent_probs": [0.4, 0.6],
        "color_tta_diff": 0.1, "coated_tta_diff": 0.2,
        "crack_tta_diff": 0.1, "indent_tta_diff": 0.1,
        "crack_conflict": "", "indent_conflict": "",
        "detection_json": {}, "rejected": False,
        "color_raw": "red", "coated_raw": "white",
        "crack_raw": "normal", "indent_raw": "normal",
    }
    snap.update(overrides)
    return snap


def test_normal_snapshot_no_pooling():
    """正常样本（无稀缺信号）不应进异常池"""
    rid = db.save_inference_record(_make_snapshot())
    pool = db.get_anomaly_list(status="pending")
    assert all(p["inference_id"] != rid for p in pool)


def test_abnormal_snapshot_auto_pooling():
    """tta 不稳定 + 冲突 → 自动入池并带任务/类型"""
    rid = db.save_inference_record(_make_snapshot(
        crack_tta_diff=0.55, crack_conflict="cls_pos_yolo_neg"))
    mine = [p for p in db.get_anomaly_list(status="pending")
            if p["inference_id"] == rid]
    types = sorted((p["task"], p["anomaly_type"]) for p in mine)
    assert ("crack", "conflict") in types
    assert ("crack", "tta_unstable") in types


def test_annotate_flow():
    """标注回填 + 状态流转 + 统计"""
    rid = db.save_inference_record(_make_snapshot(crack_tta_diff=0.55))
    mine = db.get_anomaly_list(status="pending")
    pool_ids = [p["id"] for p in mine if p["inference_id"] == rid]
    assert pool_ids
    # 标注为 confirmed
    db.annotate_anomaly(pool_ids[0], "crack", "doctor", "复核确认", "confirmed")
    stats = db.get_anomaly_stats()
    assert stats["total"] >= 1


# ============================================================
#  纯函数：异常判定
# ============================================================

def test_compute_anomaly_flags():
    flags = db.compute_anomaly_flags({
        "rejected": True, "color_tta_diff": 0.1, "crack_tta_diff": 0.5,
        "crack_conflict": "cls_pos_yolo_neg", "indent_conflict": "",
    })
    assert "rejected" in flags
    assert "tta_unstable_crack" in flags
    assert "conflict_crack" in flags
    # 正常样本无标志
    assert db.compute_anomaly_flags({
        "rejected": False, "color_tta_diff": 0.1, "crack_tta_diff": 0.2,
        "crack_conflict": "", "indent_conflict": "",
    }) == []


# ============================================================
#  conn_ctx 事务语义
# ============================================================

def test_conn_ctx_commit_and_rollback():
    # 正常提交
    with db.conn_ctx() as conn:
        conn.execute("INSERT INTO members (name, created_at, updated_at) VALUES ('a', 'x', 'x')")
    assert any(m["name"] == "a" for m in db.get_members())

    # 异常回滚
    with pytest.raises(RuntimeError):
        with db.conn_ctx() as conn:
            conn.execute("INSERT INTO members (name, created_at, updated_at) VALUES ('b', 'x', 'x')")
            raise RuntimeError("boom")
    assert all(m["name"] != "b" for m in db.get_members())


# ============================================================
#  模型版本
# ============================================================

def test_model_version_record_and_list():
    vid = db.record_model_version("crack", "abc123", "weights/x.pt",
                                  train_batch_id=1, metrics={"f1": 0.9}, is_active=True)
    versions = db.list_model_versions(task="crack")
    assert any(v["id"] == vid and v["metrics"].get("f1") == 0.9 for v in versions)


# ============================================================
#  健康提醒（空数据）
# ============================================================

def test_get_alerts_empty():
    assert db.get_alerts(1) == []
