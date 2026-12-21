"""图片资产登记及旧数据归属迁移。"""
import re
from datetime import datetime
from pathlib import Path

from api.config import settings
from api.services.db.connection import conn_ctx

IMAGE_KINDS = {"original", "segmented", "gradcam", "detection"}
_DATE = re.compile(r"^\d{8}$")
_FILE = re.compile(r"^[A-Za-z0-9_-]+\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def image_asset_url(path: Path, kind: str) -> str:
    """只接受图片存储根目录内的标准日期/文件名路径。"""
    if kind not in IMAGE_KINDS:
        raise ValueError("未知图片类型")
    relative = Path(path).resolve().relative_to((settings.image_dir / kind).resolve())
    if len(relative.parts) != 2:
        raise ValueError("图片路径不符合存储格式")
    date, filename = relative.parts
    if not _DATE.fullmatch(date) or not _FILE.fullmatch(filename):
        raise ValueError("图片路径不符合存储格式")
    prefix = "/uploads" if kind == "original" else f"/uploads/{kind}"
    return f"{prefix}/{date}/{filename}"


def register_image_asset(path: Path, *, account_id: int, kind: str,
                         member_id: int | None = None) -> str:
    """登记明确的上传账号，禁止通过重复 URL 改变已有图片所有者。"""
    url = image_asset_url(path, kind)
    with conn_ctx() as conn:
        if member_id is not None:
            member = conn.execute("SELECT account_id FROM members WHERE id=?", (member_id,)).fetchone()
            if member is None or member["account_id"] != account_id:
                raise ValueError("图片成员不属于当前账号")
        existing = conn.execute("SELECT account_id FROM image_assets WHERE url=?", (url,)).fetchone()
        if existing and existing["account_id"] != account_id:
            raise ValueError("图片已经属于其他账号")
        conn.execute("""
            INSERT OR IGNORE INTO image_assets (account_id, member_id, path, url, kind, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (account_id, member_id, str(Path(path).resolve()), url, kind,
              datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    return url


def get_image_asset(url: str, account_id: int) -> dict | None:
    with conn_ctx() as conn:
        row = conn.execute("SELECT * FROM image_assets WHERE url=? AND account_id=?",
                           (url, account_id)).fetchone()
    return dict(row) if row else None


def migrate_legacy_image_assets(conn) -> None:
    """同一 URL 只关联一个账号时才回填，归属冲突的旧图片默认不提供。"""
    candidates: dict[str, list] = {}

    def collect(path: Path, kind: str, member_id: int, account_id: int):
        try:
            url = image_asset_url(path, kind)
        except (ValueError, OSError):
            return
        candidates.setdefault(url, []).append((account_id, member_id, str(path.resolve()), kind))

    for row in conn.execute("""
        SELECT h.image_url, h.member_id, m.account_id
        FROM history h JOIN members m ON m.id=h.member_id
        UNION ALL
        SELECT i.image_url, i.member_id, m.account_id
        FROM inference_records i JOIN members m ON m.id=i.member_id
    """):
        parts = (row["image_url"] or "").split("/")
        if len(parts) == 4 and parts[:2] == ["", "uploads"]:
            collect(settings.image_dir / "original" / parts[2] / parts[3],
                    "original", row["member_id"], row["account_id"])
    for row in conn.execute("""
        SELECT i.member_id, m.account_id, i.segmented_path, i.gradcam_path, i.detection_path
        FROM inference_records i JOIN members m ON m.id=i.member_id
    """):
        for kind in ("segmented", "gradcam", "detection"):
            if row[f"{kind}_path"]:
                collect(Path(row[f"{kind}_path"]), kind, row["member_id"], row["account_id"])
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for url, rows in candidates.items():
        if len({r[0] for r in rows}) != 1:
            continue
        account_id, member_id, path, kind = rows[0]
        conn.execute("""
            INSERT OR IGNORE INTO image_assets (account_id, member_id, path, url, kind, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (account_id, member_id, path, url, kind, now))
