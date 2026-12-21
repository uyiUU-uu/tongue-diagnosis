"""Run the local API, mirroring UTF-8 output to the console and a log file."""

import codecs
from collections import deque
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


def follow_logs() -> int:
    """Show existing local/remote logs without guessing which service owns them."""
    log_dir = Path(__file__).resolve().parents[1] / "logs"
    streams = {}
    try:
        while True:
            for name in ("api_server.log", "remote_api.err.log", "remote_api.out.log"):
                path = log_dir / name
                if not path.is_file():
                    continue
                if path in streams and path.stat().st_size < streams[path].tell():
                    # A restarted launcher may replace a legacy GBK log with UTF-8.
                    streams.pop(path).close()
                if path not in streams:
                    # Older launchers emitted GBK. New launches always use UTF-8.
                    with path.open("rb") as probe:
                        try:
                            codecs.getincrementaldecoder("utf-8")().decode(probe.read(65536), final=False)
                            encoding = "utf-8-sig"
                        except UnicodeDecodeError:
                            encoding = "gbk"
                    stream = path.open(encoding=encoding, errors="replace")
                    streams[path] = stream
                    print(f"\n--- {path} ---", flush=True)
                    sys.stdout.write("".join(deque(stream, maxlen=25)))
                else:
                    stream = streams[path]
                    for line in stream:
                        sys.stdout.write(line)
            sys.stdout.flush()
            time.sleep(0.25)
    except KeyboardInterrupt:
        return 0
    finally:
        for stream in streams.values():
            stream.close()


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    log_path = project / "logs" / "api_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    if sys.argv[1:] == ["--follow"]:
        return follow_logs()

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    command = [sys.executable, "-u", "-m", "uvicorn", "api.main:app", *sys.argv[1:]]
    # Start a fresh UTF-8 log, matching the previous start_api.bat behavior.
    with log_path.open("w", encoding="utf-8") as log_file:
        def emit(text: str) -> None:
            sys.stdout.write(text)
            sys.stdout.flush()
            log_file.write(text)
            log_file.flush()

        emit(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] 启动 API，实时日志: {log_path}\n")
        process = subprocess.Popen(
            command,
            cwd=project,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        def copy_output() -> None:
            for line in process.stdout:
                emit(line)

        # Keep draining the pipe while the main thread handles Ctrl+C/shutdown.
        reader = threading.Thread(target=copy_output, daemon=True)
        reader.start()
        try:
            return_code = process.wait()
        except KeyboardInterrupt:
            # Windows delivers Ctrl+C to both processes in the console.
            try:
                return_code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                return_code = process.wait(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            reader.join()
            process.stdout.close()

        emit(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] API 服务已退出，退出码: {return_code}\n")
        return return_code


if __name__ == "__main__":
    raise SystemExit(main())
