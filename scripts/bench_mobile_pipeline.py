"""Measure the complete analysis API with real weights and an isolated database.

Run with the project's Python interpreter. No production .env, user database,
credentials, or uploaded photographs are read. Inputs are the four repository
dataset samples selected by scripts.bench_inference.default_images().
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import secrets
import sys
import tempfile
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "local_data" / "performance_20261027" / "mobile_pipeline_png_jpeg.json"
sys.path.insert(0, str(PROJECT_ROOT))
TASKS = ("color", "coated", "crack", "indent")


def encoded_variants(image_path: Path) -> tuple[tuple[int, int], dict[str, bytes]]:
    from PIL import Image, ImageOps

    with Image.open(image_path) as image:
        pixels = ImageOps.exif_transpose(image).convert("RGB")
    variants = {}
    for name, options in (("PNG", {}), ("JPEG", {"quality": 95})):
        buffer = BytesIO()
        pixels.save(buffer, format=name, **options)
        variants[name] = buffer.getvalue()
    return pixels.size, variants


def summarize_analysis(response, duration_ms: float) -> dict:
    summary = {"status": response.status_code, "elapsed_ms": round(duration_ms, 3)}
    try:
        document = response.json()
    except ValueError:
        summary["json_response"] = False
        return summary
    summary["api_code"] = document.get("code")
    if response.status_code != 200 or document.get("code") != 0:
        return summary
    data = document["data"]
    summary.update({
        "labels": {task: data[task]["name_raw"] for task in TASKS},
        "confidence": {task: data[task]["confidence"] for task in TASKS},
        "rejected": data["rejected"],
        "detection_boxes": len(data.get("detection", {}).get("boxes", [])),
        "history_saved": isinstance(data.get("history_id"), int),
        "returned_image_kinds": [kind for kind in ("segmented", "gradcam", "detection")
                                 if data.get(kind + "_image_url")],
        "response_bytes": len(response.content),
    })
    return summary


def comparison(png: dict, jpeg: dict) -> dict:
    if "labels" not in png or "labels" not in jpeg:
        return {"comparable": False}
    deltas = {task: round(jpeg["confidence"][task] - png["confidence"][task], 4) for task in TASKS}
    return {
        "comparable": True,
        "labels_match": png["labels"] == jpeg["labels"],
        "changed_tasks": [task for task in TASKS if png["labels"][task] != jpeg["labels"][task]],
        "jpeg_minus_png_confidence": deltas,
        "max_absolute_confidence_delta": max(abs(value) for value in deltas.values()),
        "rejected_matches": png["rejected"] == jpeg["rejected"],
        "detection_box_count_matches": png["detection_boxes"] == jpeg["detection_boxes"],
    }


def run_benchmark(warm_repeats: int) -> dict:
    # Importing this selection helper does not import api.config or any API code.
    from scripts.bench_inference import default_images, latency_stats

    image_paths = [Path(path) for path in default_images()]
    if len(image_paths) != 4:
        raise RuntimeError("Expected all four repository benchmark samples")
    for path in image_paths:
        path.resolve().relative_to(PROJECT_ROOT)

    original_directory = Path.cwd()
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="tongue_mobile_bench_", ignore_cleanup_errors=True) as temporary:
        temporary_root = Path(temporary).resolve()
        # .env is relative to cwd in Settings. Import the API only after entering
        # an empty temporary cwd, so it cannot load the production .env at all.
        os.chdir(temporary_root)
        for key in tuple(os.environ):
            if key.startswith("TONGUE_"):
                del os.environ[key]
        benchmark_password = secrets.token_urlsafe(18) + "A1"
        os.environ.update({
            "TONGUE_DATA_ROOT": str(temporary_root / "data"),
            "TONGUE_DB_PATH": str(temporary_root / "data" / "benchmark.db"),
            "TONGUE_WEIGHTS_DIR": str(PROJECT_ROOT / "weights"),
            "TONGUE_AUTH_ENABLED": "true",
            "TONGUE_BOOTSTRAP_USERNAME": "pipeline_benchmark",
            "TONGUE_BOOTSTRAP_PASSWORD": benchmark_password,
            "TONGUE_SECRET_KEY": secrets.token_urlsafe(48),
            "TONGUE_REGISTRATION_INVITE_HASH": "",
            "TONGUE_REQUIRE_USER_CONSENT": "false",
            "TONGUE_RATE_LIMIT_ENABLED": "false",
            "TONGUE_DB_ENGINE": "sqlite",
            "TONGUE_STORAGE_BACKEND": "local",
            "TONGUE_DEVICE": "auto",
        })
        try:
            from api.config import settings
            from api.main import app
            from api.services.model_manager import ModelManager
            from api.services.db.connection import DB_PATH
            from fastapi.testclient import TestClient

            assert not (Path.cwd() / ".env").exists()
            assert settings.data_root.resolve().is_relative_to(temporary_root)
            assert settings.db_path.resolve().is_relative_to(temporary_root)
            assert DB_PATH.resolve().is_relative_to(temporary_root)
            assert settings.image_dir.resolve().is_relative_to(temporary_root)
            assert settings.storage_backend == "local" and settings.db_engine == "sqlite"
            assert settings.auth_enabled and not settings.require_user_consent
            assert settings.weights_dir.resolve() == (PROJECT_ROOT / "weights").resolve()
            weight_hashes = {}
            for kind, path in (("segmentation", settings.segmentation_weight),
                               ("multitask", settings.multitask_weight),
                               ("detection", settings.detection_weight)):
                with path.open("rb") as handle:
                    weight_hashes[kind] = hashlib.file_digest(handle, "sha256").hexdigest()

            report = {
                "measured_at_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "in-process TestClient; full API and real weights; excludes WAN/mobile transfer",
                "isolation": {
                    "production_env_loaded": False,
                    "database_under_temporary_root": True,
                    "images_under_temporary_root": True,
                    "auth_enabled": True,
                    "consent_disabled_only_in_benchmark_process": True,
                },
                "generate_gradcam": False,
                "include_images": False,
                "weights_sha256": weight_hashes,
                "images": [],
                "warm_jpeg_repeats": [],
            }
            with TestClient(app) as client:
                report["startup_including_imports_ms"] = round((time.perf_counter() - started) * 1000, 3)
                manager = ModelManager()
                assert manager.models_loaded
                report["device"] = str(manager.device)
                login = client.post("/api/v1/auth/login", json={
                    "username": settings.bootstrap_username, "password": benchmark_password,
                })
                assert login.status_code == 200
                headers = {"Authorization": "Bearer " + login.json()["data"]["token"]}
                members = client.get("/api/v1/members", headers=headers)
                assert members.status_code == 200
                member_id = members.json()["data"][0]["id"]

                def analyze(encoded: bytes, image_format: str) -> dict:
                    media_type = "image/png" if image_format == "PNG" else "image/jpeg"
                    suffix = "png" if image_format == "PNG" else "jpg"
                    request_started = time.perf_counter()
                    response = client.post("/api/v1/tongue/analyze", headers=headers,
                        files={"file": ("benchmark." + suffix, encoded, media_type)},
                        data={"member_id": str(member_id), "include_images": "false", "generate_gradcam": "false"})
                    return summarize_analysis(response, (time.perf_counter() - request_started) * 1000)

                for index, path in enumerate(image_paths):
                    dimensions, variants = encoded_variants(path)
                    item = {
                        "image": str(path.relative_to(PROJECT_ROOT)),
                        "dimensions": list(dimensions),
                        "encoded_bytes": {name: len(data) for name, data in variants.items()},
                        "jpeg_size_reduction_percent": round((1 - len(variants["JPEG"]) / len(variants["PNG"])) * 100, 3),
                        # Alternate the order; only the first global request is cold.
                        "format_order": ["PNG", "JPEG"] if index % 2 == 0 else ["JPEG", "PNG"],
                    }
                    for image_format in item["format_order"]:
                        item[image_format] = analyze(variants[image_format], image_format)
                    item["comparison"] = comparison(item["PNG"], item["JPEG"])
                    report["images"].append(item)
                    if index == 0:
                        report["cold_first_api_request_ms"] = item["PNG"]["elapsed_ms"]
                        for _ in range(warm_repeats):
                            report["warm_jpeg_repeats"].append(analyze(variants["JPEG"], "JPEG"))
                comparisons = [item["comparison"] for item in report["images"]]
                comparable = [item for item in comparisons if item["comparable"]]
                warm_api_ms = [item[image_format]["elapsed_ms"]
                               for index, item in enumerate(report["images"])
                               for image_format in item["format_order"]
                               if not (index == 0 and image_format == "PNG")]
                warm_api_ms.extend(item["elapsed_ms"] for item in report["warm_jpeg_repeats"])
                report["summary"] = {
                    "samples": len(report["images"]),
                    "comparable_samples": len(comparable),
                    "all_labels_match": len(comparable) == len(comparisons) and all(item["labels_match"] for item in comparable),
                    "samples_with_changed_labels": sum(not item["labels_match"] for item in comparable),
                    "all_rejected_flags_match": len(comparable) == len(comparisons) and all(item["rejected_matches"] for item in comparable),
                    "all_detection_box_counts_match": len(comparable) == len(comparisons) and all(item["detection_box_count_matches"] for item in comparable),
                    "warm_api_latency": latency_stats(warm_api_ms),
                }
            return report
        finally:
            os.chdir(original_directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warm-repeats", type=int, default=2,
                        help="Additional same-image JPEG requests after the first PNG/JPEG pair")
    args = parser.parse_args()
    if args.warm_repeats < 0:
        parser.error("--warm-repeats must be nonnegative")
    output = args.output.resolve()
    # Third-party model/startup logs are deliberately kept out of the report.
    # The script prints no token, password, image content or full API response.
    with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        report = run_benchmark(args.warm_repeats)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "device": report["device"],
                      "cold_first_api_request_ms": report["cold_first_api_request_ms"],
                      "warm_jpeg_ms": [item["elapsed_ms"] for item in report["warm_jpeg_repeats"]],
                      "summary": report["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
