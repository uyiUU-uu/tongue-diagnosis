# -*- coding: utf-8 -*-
"""
推理基准（baseline）工具 — 用于重构行为验证

重构前后各跑一次并对比，确认 4 维输出与置信度零漂移。
这是「重构不改变行为」的可执行证据。

用法:
    # 重构前记录基准
    python scripts/bench_inference.py --output /tmp/baseline_before.json
    # 重构后重跑并对比
    python scripts/bench_inference.py --output /tmp/baseline_after.json
    python scripts/bench_inference.py --compare /tmp/baseline_before.json
"""
import argparse
import json
import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


# 固定图集：三色分类图 + 一张检测原图，覆盖不同场景
def default_images():
    imgs = []
    for d in ["red", "crimson", "white"]:
        jpgs = sorted(
            os.path.join(PROJECT_ROOT, f"data/tongue_color/{d}", f)
            for f in os.listdir(os.path.join(PROJECT_ROOT, f"data/tongue_color/{d}"))
            if f.lower().endswith(".jpg")
        )
        if jpgs:
            imgs.append(jpgs[0])
    det_dir = os.path.join(PROJECT_ROOT, "datasets/tongue_detect/images/train")
    det = sorted(
        os.path.join(det_dir, f) for f in os.listdir(det_dir) if f.lower().endswith(".jpg")
    )
    if det:
        imgs.append(det[0])
    return imgs


def run_inference(svc, image_paths):
    """对每张图跑一次完整推理，返回可对比的结构化结果"""
    results = []
    for p in image_paths:
        with open(p, "rb") as f:
            image_bytes = f.read()
        t0 = time.time()
        r = svc.predict(image_bytes)
        cls = r.classifications
        results.append({
            "image": os.path.relpath(p, PROJECT_ROOT),
            "latency_ms": round((time.time() - t0) * 1000, 1),
            "color": [cls["color"].name_raw, round(cls["color"].probability, 6)],
            "coated": [cls["coated"].name_raw, round(cls["coated"].probability, 6)],
            "crack": [cls["crack"].name_raw, round(cls["crack"].probability, 6)],
            "indent": [cls["indent"].name_raw, round(cls["indent"].probability, 6)],
            "rejected": r.diagnosis.rejected,
            "det_boxes": len((r.detection or {}).get("detections", []))
            if isinstance(r.detection, dict) else 0,
        })
    return results


def compare(before_path: str, after_path: str) -> bool:
    """逐项对比两次基准，返回是否零漂移"""
    before = json.load(open(before_path, encoding="utf-8"))["images"]
    after = json.load(open(after_path, encoding="utf-8"))["images"]
    all_ok = True
    for b, a in zip(before, after):
        diffs = []
        for k in ["color", "coated", "crack", "indent"]:
            if b[k][0] != a[k][0]:
                diffs.append(f"{k} 类别 {b[k][0]}->{a[k][0]} (漂移!)")
            elif abs(b[k][1] - a[k][1]) > 1e-4:
                diffs.append(f"{k} 置信度 {b[k][1]}->{a[k][1]}")
        if b["rejected"] != a["rejected"]:
            diffs.append(f"rejected {b['rejected']}->{a['rejected']}")
        if b["det_boxes"] != a["det_boxes"]:
            diffs.append(f"det_boxes {b['det_boxes']}->{a['det_boxes']}")
        status = "OK" if not diffs else "DIFF"
        if diffs:
            all_ok = False
        print(f"[{status}] {os.path.basename(b['image'])}")
        for d in diffs:
            print(f"      {d}")
    print()
    print("结论:", "零漂移 ✓" if all_ok else "存在漂移，需排查 ✗")
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="推理基准工具")
    ap.add_argument("--output", default=None, help="基准输出 json 路径")
    ap.add_argument("--compare", default=None, help="与历史基准对比")
    ap.add_argument("--image", action="append", default=None, help="额外指定图片路径(可多次)")
    args = ap.parse_args()

    if args.compare:
        if not args.output:
            print("对比模式需要 --output 指向本次运行结果")
            sys.exit(1)
        after = json.load(open(args.output, encoding="utf-8"))["images"]
        before = json.load(open(args.compare, encoding="utf-8"))["images"]
        # 简化：直接调 compare
        compare(args.compare, args.output)
        return

    from api.services.model_manager import ModelManager
    from api.services.inference_service import InferenceService

    mm = ModelManager()
    svc = InferenceService(mm)

    images = default_images()
    if args.image:
        images = args.image

    results = run_inference(svc, images)
    payload = {
        "device": str(mm.device),
        "images": results,
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"基准已保存: {args.output}")
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
