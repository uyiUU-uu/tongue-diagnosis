"""Create/rotate an invitation for registration without printing the secret."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import re
import secrets

PROJECT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT / ".env"
CODE_FILE = PROJECT / "local_data" / "cloudflare" / "invite_code.txt"
KEY = "TONGUE_REGISTRATION_INVITE_HASH"
SETTING = re.compile(r"^" + KEY + r"\s*=.*$", re.MULTILINE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotate", action="store_true", help="Replace the invitation for future registrations.")
    args = parser.parse_args()
    text = ENV_FILE.read_text(encoding="utf-8-sig") if ENV_FILE.exists() else ""
    current = SETTING.search(text)
    if CODE_FILE.exists() and not args.rotate:
        code = CODE_FILE.read_text(encoding="utf-8-sig").strip()
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if current and current.group().split("=", 1)[1].strip().strip('"\'').lower() == digest:
            print(f"Existing invitation preserved: {CODE_FILE}")
            return
        raise SystemExit("Invitation/config mismatch. Review the existing files or explicitly use --rotate.")
    if current and current.group().split("=", 1)[1].strip() and not args.rotate:
        raise SystemExit("A registration hash already exists. Use --rotate only to replace the invitation.")

    code = secrets.token_urlsafe(24)
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    replacement = f"{KEY}={digest}"
    updated = SETTING.sub(replacement, text) if current else text.rstrip() + "\n" + replacement + "\n"
    CODE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CODE_FILE.write_text(code + "\n", encoding="utf-8")
    temporary = ENV_FILE.with_name(".env.invite.tmp")
    temporary.write_text(updated, encoding="utf-8")
    os.replace(temporary, ENV_FILE)
    print(f"Invitation saved locally: {CODE_FILE}")
    print("Registration hash configured. Restart the API to apply it.")
    print("Existing account passwords and sessions have not been changed.")


if __name__ == "__main__":
    main()
