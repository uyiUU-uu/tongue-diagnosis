# -*- coding: utf-8 -*-
"""
外台秘要 U+0006 清洗脚本

背景：
    外台秘要.txt 在位置 114982 处含有一个 U+0006 (ACK) 控制字符，
    该字符会被 api.services.text_documents.decode_text_document 拒绝
    （ord < 32 且不在 \\t\\n\\r 中），导致上传失败。

清洗策略：
    - 仅删除 U+0006 这一个异常控制字符（替换为空字符串）
    - 不使用 errors=ignore / replace 批量丢弃其他字符
    - 保留所有正常汉字、标点、段落和 UTF-8 文本
    - 清洗副本必须通过 decode_text_document 验证

输出：
    - 清洗副本保存到 local_data/prepared_classics/外台秘要.txt
    - 打印原件哈希、副本哈希、处理位置和变更数量
"""
import hashlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = Path(r"C:\Users\31553\Desktop\中医古籍原文\外台秘要.txt")
DST_DIR = PROJECT_ROOT / "local_data" / "prepared_classics"
DST_PATH = DST_DIR / "外台秘要.txt"


def clean_text(text: str) -> tuple[str, list[dict]]:
    """删除 U+0006 控制字符，返回清洗后文本和变更记录。

    仅删除 U+0006 (ACK)，不处理其他字符。所有变更位置和上下文被记录。
    """
    changes = []
    cleaned_chars = []
    for i, ch in enumerate(text):
        if ch == "\x06":
            start = max(0, i - 30)
            end = min(len(text), i + 30)
            changes.append({
                "position": i,
                "char_code": 0x0006,
                "context_before": text[start:i],
                "context_after": text[i + 1:end],
            })
            # 跳过该字符（删除）
            continue
        cleaned_chars.append(ch)
    return "".join(cleaned_chars), changes


def verify_decoded_text(text: str) -> None:
    """模拟 decode_text_document 的控制字符校验，确保清洗后文本可通过验证。"""
    for i, ch in enumerate(text):
        if (ord(ch) < 32 and ch not in "\t\n\r") or ord(ch) == 127:
            raise ValueError(
                f"清洗后仍含控制字符: 位置 {i}, U+{ord(ch):04X}"
            )
    if not text.strip():
        raise ValueError("清洗后文本为空")


def main():
    if not SRC_PATH.exists():
        print(f"错误：源文件不存在: {SRC_PATH}", file=sys.stderr)
        sys.exit(1)

    raw = SRC_PATH.read_bytes()
    src_sha256 = hashlib.sha256(raw).hexdigest()

    # UTF-8 严格解码
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        print(f"错误：UTF-8 解码失败: {exc}", file=sys.stderr)
        sys.exit(2)

    # 清洗
    cleaned_text, changes = clean_text(text)
    cleaned_bytes = cleaned_text.encode("utf-8")
    dst_sha256 = hashlib.sha256(cleaned_bytes).hexdigest()

    # 验证清洗后文本可通过 decode_text_document 校验
    try:
        verify_decoded_text(cleaned_text)
    except ValueError as exc:
        print(f"错误：清洗后验证失败: {exc}", file=sys.stderr)
        sys.exit(2)

    # 写入清洗副本
    DST_DIR.mkdir(parents=True, exist_ok=True)
    DST_PATH.write_bytes(cleaned_bytes)

    # 输出报告
    print("外台秘要清洗完成")
    print(f"  源文件:       {SRC_PATH}")
    print(f"  清洗副本:     {DST_PATH}")
    print(f"  原件字节数:   {len(raw)}")
    print(f"  副本字节数:   {len(cleaned_bytes)}")
    print(f"  原件字符数:   {len(text)}")
    print(f"  副本字符数:   {len(cleaned_text)}")
    print(f"  原件SHA256:   {src_sha256}")
    print(f"  副本SHA256:   {dst_sha256}")
    print(f"  变更数量:     {len(changes)}")
    for change in changes:
        print(f"    位置 {change['position']} U+{change['char_code']:04X}: "
              f"...{change['context_before']!r}[删除]{change['context_after']!r}...")
    print(f"  验证:         通过 decode_text_document 控制字符检查")


if __name__ == "__main__":
    main()