# -*- coding: utf-8 -*-
"""
旧数据目录迁移工具

背景：项目数据目录默认值从写死的 D:/本地数据库 改为项目内 local_data/。
本脚本把旧目录的数据**复制**（不删除源目录，确认无误后可手动删除）到新目录。

用法:
    python scripts/migrate_data.py                # 旧默认路径 → 项目 local_data/
    python scripts/migrate_data.py --force        # 目标已有数据时仍强制合并
    python scripts/migrate_data.py --dry-run      # 只打印将复制的文件，不执行

迁移后验证无误，可删除旧目录释放空间。
"""
import argparse
import shutil
import sys
from pathlib import Path

LEGACY_ROOT = Path(r"D:/本地数据库")
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NEW_ROOT = PROJECT_ROOT / "local_data"


def iter_files(src: Path):
    for p in src.rglob("*"):
        if p.is_file():
            yield p, p.relative_to(src)


def main() -> int:
    parser = argparse.ArgumentParser(description="迁移旧数据目录到项目 local_data/")
    parser.add_argument("--force", action="store_true", help="目标已有数据时仍强制合并")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不复制")
    args = parser.parse_args()

    if not LEGACY_ROOT.is_dir():
        print(f"[跳过] 旧目录不存在: {LEGACY_ROOT}")
        return 0
    if LEGACY_ROOT.resolve() == NEW_ROOT.resolve():
        print("[跳过] 旧目录与新目录相同")
        return 0

    db_new = NEW_ROOT / "tongue_health.db"
    if db_new.exists() and not args.force:
        print(f"[中止] 目标已存在数据库: {db_new}")
        print("       如确认要合并覆盖，请加 --force；否则请先备份。")
        return 1

    files = list(iter_files(LEGACY_ROOT))
    total = sum(f.stat().st_size for f, _ in files)
    print(f"旧目录: {LEGACY_ROOT}")
    print(f"新目录: {NEW_ROOT}")
    print(f"待复制: {len(files)} 个文件, 共 {total / 1024 / 1024:.1f} MB")

    if args.dry_run:
        for _, rel in files[:50]:
            print(f"  [计划] {rel}")
        if len(files) > 50:
            print(f"  ... 其余 {len(files) - 50} 个省略")
        return 0

    for i, (src, rel) in enumerate(files, 1):
        dst = NEW_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        if i % 200 == 0:
            print(f"  进度 {i}/{len(files)}")

    # 校验：文件数与总字节数一致
    copied = list(iter_files(NEW_ROOT))
    copied_size = sum(f.stat().st_size for f, _ in copied)
    if len(copied) >= len(files) and copied_size >= total:
        print(f"[完成] 校验通过: {len(copied)} 个文件已就位。")
        print("下一步：")
        print("  1. 重启服务，确认历史记录/图片可正常访问")
        print(f"  2. 确认无误后手动删除旧目录: {LEGACY_ROOT}")
        return 0
    print(f"[失败] 校验不一致: 源 {len(files)} 个/{total} 字节, 目标 {len(copied)} 个/{copied_size} 字节")
    return 1


if __name__ == "__main__":
    sys.exit(main())
