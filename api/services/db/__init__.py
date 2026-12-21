# -*- coding: utf-8 -*-
"""本地数据库包 — 双引擎抽象层（SQLite / PostgreSQL）

模块划分：connection 连接与建表 / members 成员 / accounts 账号 / history 历史与快照
          fingerprint 舌象指纹 / alerts 健康提醒 / anomaly 异常样本池
          dataset 数据集导出与模型版本 / backup 备份与临时图片清理
          assets 图片资产登记
"""
from api.services.db.connection import (
    _get_conn, conn_ctx, init_db, DB_PATH,
    adapt_sql, get_last_id, _column_exists,
    DBConnection, DBCursor, _IS_POSTGRES, PK_TYPE,
)
from api.services.db.members import (
    get_members, get_member, member_belongs_to_account,
    add_member, update_member, delete_member,
)
from api.services.db.accounts import (
    count_accounts, create_account, get_account, get_account_by_username,
    get_account_role, update_account_role, record_consent, has_consent,
    get_consent_info,
    create_account_with_default_member, UsernameAlreadyExists,
    get_account_profile, update_account_nickname, update_account_password,
    increment_token_version, get_token_version,
)
from api.services.db.history import (
    save_history, compute_anomaly_flags, _parse_anomaly_flag,
    save_inference_record, get_history_list, get_history_stats, get_history_detail,
    get_trend, delete_history, get_history_count,
)
from api.services.db.fingerprint import get_fingerprint
from api.services.db.alerts import ALERT_RULES, get_alerts
from api.services.db.anomaly import get_anomaly_list, get_anomaly_stats, annotate_anomaly
from api.services.db.dataset import (
    export_anomaly_samples, record_dataset_export,
    record_model_version, list_model_versions,
)
from api.services.db.backup import (
    backup_db_only,
    backup_database,
    cleanup_temp_images,
    restore_db,
    _backup_postgres,
    _backup_sqlite,
    _parse_pg_url,
    _safe_pg_url,
    _pg_connect_args,
    _pg_env,
    _normalize_pg_url,
)
from api.services.db.assets import register_image_asset, get_image_asset, image_asset_url
from api.services.db.report_drafts import (
    get_latest_draft, list_draft_versions, save_draft, sign_report, delete_drafts,
)
