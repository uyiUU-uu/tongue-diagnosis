"""Decode uploaded text documents without silently replacing corrupt content."""

import codecs


MAX_TEXT_DOCUMENT_BYTES = 5 * 1024 * 1024


def decode_text_document(raw: bytes) -> tuple[str, str]:
    """Return normalized text and its encoding, or raise a readable ValueError."""
    if not raw:
        raise ValueError("TXT 文件为空，请选择包含正文的文件")

    # UTF-32 BOMs start with the UTF-16 BOM, so check the longer BOMs first.
    if raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        encodings = ("utf-32",)
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        encodings = ("utf-16",)
    elif raw.startswith(codecs.BOM_UTF8):
        encodings = ("utf-8-sig",)
    else:
        encodings = ("utf-8", "gb18030")

    text = None
    encoding = ""
    for candidate in encodings:
        try:
            text = raw.decode(candidate, errors="strict")
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("无法读取 TXT 编码，请将文件另存为 UTF-8 后重试")

    # NUL and other binary control characters must not enter searchable text.
    if any((ord(char) < 32 and char not in "\t\n\r") or ord(char) == 127
           for char in text):
        raise ValueError("文件含有非文本内容，请上传有效的 TXT 文档")
    if not text.strip():
        raise ValueError("TXT 文件没有正文，请选择包含文字的文件")

    return text.replace("\r\n", "\n").replace("\r", "\n"), encoding
