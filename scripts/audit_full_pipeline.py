"""Capture the actual default InferenceService pipeline without business writes.

Only chosen validation originals and read-only registered original assets are read.
The production predict method is called unchanged; temporary instance/module
wrappers observe its inputs and outputs and are restored after each call.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import html
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from collections import Counter

import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_OUT = ROOT / "outputs/stages12_20261030/pipeline"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def pixels(path):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
        h = hashlib.sha256()
        h.update(str(image.size).encode())
        h.update(image.tobytes())
        return h.hexdigest(), list(image.size)


def jsonable(value):
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump())
    if hasattr(value, "detach"):
        return jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite numeric pipeline output")
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), ensure_ascii=False, indent=2), encoding="utf-8")


def input_inventory(out):
    review_path = ROOT / "outputs/inference_alignment_20261030/review_subset/review_subset.json"
    manifest_path = ROOT / "outputs/training_data_v3/classification.json"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha(manifest_path) != review["manifest_sha256"]:
        raise ValueError("Representative review no longer matches its frozen parent manifest")
    test = manifest["partitions"]["test"]
    test_groups = {r["group"] for r in test}
    test_paths = {str((ROOT / r["path"]).resolve()) for r in test}
    test_pixels = {r.get("pixel_sha256") for r in test}
    test_sha = {r.get("sha256") for r in test}
    # Compare only stored test identities. Never open a test image.
    entries = []
    for case in review["cases"]:
        if case["partition"] != "val" or case["group"] in test_groups:
            raise ValueError("A representative case is not isolated from frozen test groups")
        entries.append({"path": str((ROOT / case["original_path"]).resolve()),
                        "origin": "representative_validation_original", "reference": case["review_id"],
                        "group": case["group"], "semantic_review": "pending"})
    db_path = ROOT / "local_data/tongue_health.db"
    before = {"path": str(db_path), "sha256": sha(db_path)}
    with contextlib.closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        assets = conn.execute("SELECT id,path FROM image_assets WHERE kind='original' ORDER BY id").fetchall()
        before["counts"] = {table: conn.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]
                            for table in ("history", "inference_records", "image_assets", "anomaly_pool")}
    for asset_id, stored in assets:
        path = Path(stored.replace("\\\\", "\\"))
        if not path.is_absolute():
            path = ROOT / path
        if not path.resolve().is_relative_to((ROOT / "local_data/images/original").resolve()):
            raise ValueError("Registered original asset lies outside its expected directory")
        entries.append({"path": str(path.resolve()), "origin": "registered_business_original",
                        "reference": "asset-" + str(asset_id), "semantic_review": "unlabelled"})
    unique, seen, duplicates = [], {}, []
    for entry in entries:
        path = Path(entry["path"])
        if str(path) in test_paths:
            raise ValueError("Input path belongs to frozen test")
        digest, size = pixels(path)
        file_digest = sha(path)
        if digest in test_pixels or file_digest in test_sha:
            raise ValueError("Input exactly matches stored frozen test identity")
        entry.update(file_sha256=file_digest, pixel_sha256=digest, original_size=size)
        if digest in seen:
            seen[digest]["also_registered_as"].append({k: entry[k] for k in ("origin", "reference")})
            duplicates.append({"kept": seen[digest]["case_id"], "origin": entry["origin"], "reference": entry["reference"]})
        else:
            entry.update(case_id="C{:03d}".format(len(unique) + 1), also_registered_as=[])
            seen[digest] = entry
            unique.append(entry)
    inventory = {"representative_entries": len(review["cases"]), "business_asset_entries": len(assets),
                 "unique_pixel_inputs": len(unique), "duplicates": duplicates, "cases": unique,
                 "review_sha256": sha(review_path), "manifest_sha256": sha(manifest_path),
                 "frozen_test_images_opened": 0, "database_before": before,
                 "limitations": ["Pixel identity does not establish subject independence.",
                                  "Deliberately selected errors and unlabelled business images are diagnostic inputs, not an accuracy sample."]}
    write_json(out / "input_inventory.json", inventory)
    return inventory


class PipelineObserver:
    def __init__(self, svc, directory):
        self.svc, self.directory = svc, directory
        self.metadata = {"events": [], "artifacts": {}, "numeric_flags": [], "technical_flags": []}
        self.saved = []

    def image(self, key, image):
        path = self.directory / (key + ".png")
        image.save(path)
        self.metadata["artifacts"][key] = path.name
        return image

    def wrap(self, obj, name, handler):
        original = getattr(obj, name)
        had_instance = name in getattr(obj, "__dict__", {})
        self.saved.append((obj, name, original, had_instance))
        def wrapped(*args, **kwargs):
            self.metadata["events"].append(name)
            return handler(original, *args, **kwargs)
        setattr(obj, name, wrapped)

    def __enter__(self):
        from api.services import inference_service as module
        self.directory.mkdir(parents=True, exist_ok=True)
        def load(original, data):
            image = original(data)
            self.image("original", image)
            return image
        self.wrap(module, "load_image_from_bytes", load)

        def cast(original, image):
            result = original(image)
            self.metadata["color_cast"] = jsonable(result)
            return result
        self.wrap(module, "detect_color_cast", cast)

        def mask(original, image):
            self.image("segmentation_input", image)
            result = original(image)
            self.image("full_mask", Image.fromarray(result))
            positive = result > 0
            self.metadata["segmentation"] = {
                "input_size": list(image.size), "mask_shape": list(result.shape),
                "positive_pixels": int(positive.sum()), "area_ratio": float(positive.mean()),
                "mask_values": np.unique(result).tolist(),
                "touches_image_boundary": bool(positive[0].any() or positive[-1].any() or positive[:, 0].any() or positive[:, -1].any())}
            if result.shape != (image.height, image.width):
                raise ValueError("Mask and segmentation input geometry do not match")
            if self.metadata["segmentation"]["touches_image_boundary"]:
                self.metadata["technical_flags"].append("mask_touches_original_boundary_requires_visual_review")
            return result
        self.wrap(self.svc.mm.segmenter, "predict_mask_auto", mask)

        def segment(original, image):
            result = original(image)
            cropped, overlay, cropped_mask = result
            self.image("segmentation_overlay", overlay)
            self.image("crop", cropped)
            self.image("crop_mask", cropped_mask)
            self.metadata["crop_size"] = list(cropped.size)
            if cropped.size != cropped_mask.size:
                raise ValueError("Crop and crop mask geometry mismatch")
            return result
        self.wrap(self.svc, "_segment_with_validation", segment)

        def prepare(original, image, mask_image):
            result = original(image, mask_image)
            self.image("classifier_preprocessed", result)
            return result
        self.wrap(self.svc, "_prepare_classifier_crop", prepare)

        def quality(original, image):
            result = original(image)
            self.metadata["quality"] = jsonable(result)
            return result
        self.wrap(module, "assess_quality", quality)

        def classify(original, *args, **kwargs):
            result = original(*args, **kwargs)
            classifications, original_probs, flipped_probs = result
            self.metadata["classifier_input_tensor_shape"] = list(args[1].shape)
            self.metadata["classification_before_fusion"] = jsonable(classifications)
            self.metadata["probabilities_original"] = jsonable(original_probs)
            self.metadata["probabilities_flipped"] = jsonable(flipped_probs)
            return result
        self.wrap(module, "_classify", classify)

        def detect(original, image, **kwargs):
            result = original(image, **kwargs)
            self.metadata["detection"] = jsonable(result.to_dict())
            if result.image_with_boxes is not None:
                self.image("detection", result.image_with_boxes)
            return result
        self.wrap(self.svc.detector, "predict", detect)

        def fuse(original, classifications, det_result):
            self.metadata["before_detection_fusion"] = jsonable(classifications)
            result = original(classifications, det_result)
            self.metadata["after_detection_fusion"] = jsonable(result)
            return result
        self.wrap(self.svc, "fuse_with_detection", fuse)

        def enhance(original, classifications, det_result, **kwargs):
            self.metadata["before_indent_postprocess"] = jsonable(classifications)
            result = original(classifications, det_result, **kwargs)
            self.metadata["after_indent_postprocess"] = jsonable(result)
            return result
        self.wrap(self.svc, "enhance_indent_prediction", enhance)
        return self

    def __exit__(self, *unused):
        for obj, name, original, had_instance in reversed(self.saved):
            if had_instance:
                setattr(obj, name, original)
            else:
                delattr(obj, name)


def run_case(svc, case, out, suffix=""):
    from api.services.inference_service import NoTongueDetectedError, PoorImageQualityError
    directory = out / "cases" / (case["case_id"] + suffix)
    start = time.perf_counter()
    with PipelineObserver(svc, directory) as observer:
        try:
            result = svc.predict(Path(case["path"]).read_bytes(), generate_gradcam=False, include_images=False)
            observer.metadata.update(status="diagnosis_rejected" if result.diagnosis.rejected else "completed",
                                     classifications=jsonable(result.classifications),
                                     diagnosis=jsonable(result.diagnosis), detection=jsonable(result.detection))
        except (NoTongueDetectedError, PoorImageQualityError) as exc:
            observer.metadata.update(status="quality_rejected", rejection_type=type(exc).__name__, reason=str(exc))
        except Exception as exc:
            observer.metadata.update(status="engineering_error", error_type=type(exc).__name__, reason=str(exc))
    observer.metadata.update(case_id=case["case_id"], elapsed_seconds=round(time.perf_counter() - start, 4),
                             stages_reached=len(observer.metadata["events"]), semantic_labels_confirmed=False)
    write_json(directory / "result.json", observer.metadata)
    return observer.metadata


def stability_signature(result):
    return {key: result.get(key) for key in ("status", "classifications", "detection", "reason")}


def render_report(out, inventory, results, repeats, identity):
    status = Counter(r["status"] for r in results)
    stability = []
    for repeated in repeats:
        first = next(r for r in results if r["case_id"] == repeated["case_id"])
        # Request IDs and wall-clock timings are intentionally excluded.
        identical = stability_signature(first) == stability_signature(repeated)
        stability.append({"case_id": repeated["case_id"], "exact_output_match": identical})
    summary = {"schema": "real-default-full-pipeline-v1", "input_counts": {
        k: inventory[k] for k in ("representative_entries", "business_asset_entries", "unique_pixel_inputs")},
        "status_counts": dict(status), "repeat_checks": stability,
        "total_elapsed_seconds": round(sum(r["elapsed_seconds"] for r in results), 3),
        "boundary_review_cases": [r["case_id"] for r in results if r["technical_flags"]],
        "engineering_error_cases": [r["case_id"] for r in results if r["status"] == "engineering_error"],
        "test_images_opened": 0, "gradcam_generated": False, "business_db_written": False,
        "training_started": False, "weights_replaced": False,
        "clinical_accuracy_estimated": False, "semantic_labels_confirmed": 0,
        "technical_visual_review": "pending", "stage_two_gate": "pending_visual_review"}
    write_json(out / "summary.json", summary)
    write_json(out / "results.json", results)
    write_json(out / "repeat_results.json", repeats)
    cards = []
    thumbs = []
    for result in results:
        case_id = result["case_id"]
        labels = [("original", "原图"), ("segmentation_overlay", "掩码叠加"), ("crop", "裁剪"),
                  ("classifier_preprocessed", "分类输入"), ("detection", "检测")]
        images = []
        for key, label in labels:
            filename = result["artifacts"].get(key)
            if filename:
                src = "cases/" + case_id + "/" + filename
                images.append('<figure><img loading="lazy" src="' + src + '"><figcaption>' + label + '</figcaption></figure>')
        reason = result.get("reason") or result.get("diagnosis", {}).get("text", "")
        cards.append('<article><h2>' + case_id + ' · ' + html.escape(result["status"]) + '</h2><p>' + html.escape(reason) +
                     '</p><div class="row">' + ''.join(images) + '</div><details><summary>阶段数据</summary><pre>' +
                     html.escape(json.dumps(result, ensure_ascii=False, indent=2)) + '</pre></details></article>')
        thumb = Image.new("RGB", (600, 160), "#fffdf9")
        draw = ImageDraw.Draw(thumb)
        draw.text((5, 4), case_id + " " + result["status"], fill="black")
        for index, key in enumerate(("original", "segmentation_overlay", "crop", "classifier_preprocessed")):
            if key in result["artifacts"]:
                image = Image.open(out / "cases" / case_id / result["artifacts"][key]).convert("RGB")
                image.thumbnail((145, 130))
                thumb.paste(image, (index * 150 + (145 - image.width) // 2, 25))
        thumbs.append(thumb)
    for start in range(0, len(thumbs), 12):
        batch = thumbs[start:start + 12]
        sheet = Image.new("RGB", (1200, 160 * math.ceil(len(batch) / 2)), "white")
        for index, thumb in enumerate(batch):
            sheet.paste(thumb, ((index % 2) * 600, (index // 2) * 160))
        sheet.save(out / ("contact_{:02d}.jpg".format(start // 12 + 1)), quality=92)
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>真实原图全链路技术验收</title><style>body{font:15px sans-serif;margin:24px;background:#f6f2eb;color:#33291f}article{background:white;padding:18px;margin:18px 0;border-radius:12px}.row{display:flex;flex-wrap:wrap}figure{margin:5px;width:180px}img{max-width:180px;max-height:240px}pre{white-space:pre-wrap;overflow-wrap:anywhere}figcaption{font-size:13px}</style><h1>真实默认权重 · 原图全链路技术验收</h1><p>仅技术诊断；不估计总体准确率，不确认医学标签，不读冻结test，不写业务库。</p><pre>' + html.escape(json.dumps(summary, ensure_ascii=False, indent=2)) + '</pre>' + ''.join(cards) + '</html>'
    (out / "index.html").write_text(page, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--continue-pilot", action="store_true", help="Reuse the five identity-checked pilot results, then finish remaining inputs")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "yolo_runtime").mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "yolo_runtime"))
    from api.config import settings
    from api.services.model_manager import ModelManager
    from api.services.inference_service import InferenceService
    from api.services.classification import TASK_THRESHOLDS
    from src.utils.training_manifest import load_training_checkpoint
    weights = {"segmentation": settings.segmentation_weight, "multitask": settings.multitask_weight, "detection": settings.detection_weight}
    if any(not p.is_file() for p in weights.values()):
        raise ValueError("A default production model weight is missing")
    weight_hashes = {name: sha(path) for name, path in weights.items()}
    previous_inventory = json.loads((out / "input_inventory.json").read_text(encoding="utf-8")) if args.continue_pilot else None
    previous_identity = json.loads((out / "identity.json").read_text(encoding="utf-8")) if args.continue_pilot else None
    inventory = input_inventory(out)
    checkpoint = load_training_checkpoint(str(weights["multitask"]), map_location="cpu")
    checkpoint_metadata = {k: v for k, v in checkpoint.items() if k not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict") and isinstance(v, (str, int, float, bool, type(None)))}
    tracked = ["api/services/inference_service.py", "api/services/model_manager.py", "api/services/classification.py", "api/services/postprocess.py", "api/services/diagnosis_engine.py", "src/segmentation/inference.py", "src/utils/preprocess.py", "src/utils/transforms.py", "src/multitask/prediction.py"]
    identity = {"weight_paths": {k: str(v) for k, v in weights.items()}, "weights_sha256": weight_hashes,
                "checkpoint_metadata": checkpoint_metadata, "source_sha256": {name: sha(ROOT / name) for name in tracked},
                "config": {key: jsonable(getattr(settings, key)) for key in ("enable_preseg_white_balance", "color_cast_reject_ratio", "min_tongue_area_ratio", "max_tongue_area_ratio", "detection_conf_threshold", "detection_iou_threshold", "detection_img_size", "task_low_conf_thresholds", "reject_confidence_threshold")},
                "classification_thresholds": TASK_THRESHOLDS, "gradcam": False, "input_identity": sha(out / "input_inventory.json")}
    mm = ModelManager()
    missing = sorted(set(mm.multitask_model.state_dict()) - set(checkpoint["model_state_dict"]))
    unexpected = sorted(set(checkpoint["model_state_dict"]) - set(mm.multitask_model.state_dict()))
    identity.update(device=str(mm.device), classifier_img_size=mm.classifier_img_size, classifier_input_profile=mm.classifier_input_profile,
                    classifier_missing_state_keys=missing, classifier_unexpected_state_keys=unexpected)
    identity["audit_runner_sha256"] = sha(__file__)
    if args.continue_pilot:
        if previous_inventory["cases"] != inventory["cases"] or previous_identity["weights_sha256"] != identity["weights_sha256"] or previous_identity["source_sha256"] != identity["source_sha256"]:
            raise ValueError("Pilot identities changed; cannot reuse its results")
    write_json(out / "identity.json", identity)
    if missing or unexpected:
        raise ValueError("Default classifier state structure mismatch; inspect identity.json before continuing")
    svc = InferenceService(mm)
    results, repeats = [], []
    for index, case in enumerate(inventory["cases"]):
        if args.pilot_only and index >= 5:
            break
        if args.continue_pilot and index < 5:
            result = json.loads((out / "cases" / case["case_id"] / "result.json").read_text(encoding="utf-8"))
            if result["status"] == "engineering_error":
                raise ValueError("Cannot resume an unsuccessful pilot")
        else:
            result = run_case(svc, case, out)
        results.append(result)
        write_json(out / "progress.json", {"processed": len(results), "total": len(inventory["cases"]), "counts": dict(Counter(r["status"] for r in results)), "last_case": result["case_id"]})
        print(json.dumps({"case": case["case_id"], "status": result["status"], "seconds": result["elapsed_seconds"]}), flush=True)
        if len(results) == 5:
            write_json(out / "pilot.json", {"processed": 5, "counts": dict(Counter(r["status"] for r in results)), "elapsed_seconds": sum(r["elapsed_seconds"] for r in results)})
            print("PILOT_COMPLETE", flush=True)
        if result["status"] == "engineering_error":
            print("ENGINEERING_STOP " + result.get("reason", ""), flush=True)
            break
    if len(results) == len(inventory["cases"]):
        for case in inventory["cases"][:5]:
            repeats.append(run_case(svc, case, out, "_repeat"))
    summary = render_report(out, inventory, results, repeats, identity)
    after = {name: sha(path) for name, path in weights.items()}
    if after != weight_hashes:
        raise ValueError("Model weights changed during audit")
    db = inventory["database_before"]
    summary["business_database_hash_unchanged"] = sha(db["path"]) == db["sha256"]
    summary["weights_hashes_unchanged"] = True
    summary["source_hashes_unchanged"] = {name: sha(ROOT / name) == value for name, value in identity["source_sha256"].items()}
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=True), flush=True)
    return 1 if summary["engineering_error_cases"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
