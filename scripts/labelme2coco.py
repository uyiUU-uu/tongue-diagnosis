# -*- coding: utf-8 -*-
"""
LabelMe 多边形标注 → COCO 格式转换

与矩形框格式的关键区别：本脚本**保留多边形 segmentation**。
舌体轮廓是不规则多边形，用矩形框表达会引入大量背景噪声，
Mask R-CNN / Detectron2 / MMDetection 的实例分割都需要 segmentation 字段。

用法:
    python -m scripts.labelme2coco --data-dir data --output data/annotations/labelme_coco.json
    python -m scripts.labelme2coco --data-dir data --output out.json --limit 50   # 小样本试跑

输出结构:
    {
      "images":      [{id, file_name, width, height}],
      "annotations": [{id, image_id, category_id, segmentation, bbox, area, iscrowd}],
      "categories":  [{id, name, supercategory}]
    }
"""
import argparse
import json
import os
from pathlib import Path


def polygon_area(points):
    """鞋带公式（Shoelace）计算多边形面积"""
    if len(points) < 3:
        return 0.0
    s = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def polygon_bbox(points):
    """从多边形顶点计算外接矩形 [x, y, w, h]"""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, y_min = min(xs), min(ys)
    return [x_min, y_min, max(xs) - x_min, max(ys) - y_min]


def _image_size_fallback(img_path):
    """json 里没有尺寸时，用 PIL 读图片兜底"""
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return im.size[0], im.size[1]
    except Exception:
        return None, None


def convert(data_dir: str, output_path: str, supercategory: str = "tongue",
            limit: int = None) -> dict:
    """扫描 data_dir 下全部 LabelMe json，合并为一个 COCO 数据集"""
    data_dir = Path(data_dir)
    json_files = sorted(data_dir.rglob("*.json"))
    if limit:
        json_files = json_files[:limit]

    images = []
    annotations = []
    categories = []
    cat_name_to_id = {}

    img_id = 0
    ann_id = 0
    skipped = []

    for jf in json_files:
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as e:
            skipped.append((str(jf), f"json 解析失败: {e}"))
            continue

        shapes = data.get("shapes") or []
        if not shapes:
            skipped.append((str(jf), "无 shapes"))
            continue

        # 图片尺寸：优先 json 字段，缺失则读图片
        w = data.get("imageWidth")
        h = data.get("imageHeight")
        image_path = data.get("imagePath") or (jf.stem + ".jpg")
        abs_img = (jf.parent / image_path)
        if not abs_img.exists():
            abs_img = jf.parent / (jf.stem + ".jpg")
        if not w or not h:
            w, h = _image_size_fallback(abs_img)
        if not w or not h:
            skipped.append((str(jf), "无法确定图片尺寸"))
            continue

        img_id += 1
        # COCO 的 file_name 用相对 data_dir 的路径，便于数据集整体搬运
        try:
            file_name = str(abs_img.relative_to(data_dir)).replace("\\", "/")
        except ValueError:
            file_name = abs_img.name

        images.append({
            "id": img_id,
            "file_name": file_name,
            "width": int(w),
            "height": int(h),
        })

        for shape in shapes:
            label = shape.get("label") or "unknown"
            points = shape.get("points") or []
            if len(points) < 3:
                continue

            if label not in cat_name_to_id:
                cat_name_to_id[label] = len(categories) + 1
                categories.append({
                    "id": cat_name_to_id[label],
                    "name": label,
                    "supercategory": supercategory,
                })

            ann_id += 1
            seg = [float(v) for pt in points for v in pt]
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_name_to_id[label],
                "segmentation": [seg],
                "bbox": [round(v, 2) for v in polygon_bbox(points)],
                "area": round(polygon_area(points), 2),
                "iscrowd": 0,
            })

    coco = {
        "info": {
            "description": "Tongue diagnosis dataset (LabelMe polygons -> COCO)",
            "source_dir": str(data_dir),
            "note": "segmentation 为舌体轮廓多边形，非矩形框",
        },
        "licenses": [{"id": 1, "name": "unknown"}],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output": str(out),
        "images": len(images),
        "annotations": len(annotations),
        "categories": [c["name"] for c in categories],
        "skipped": len(skipped),
        "skip_samples": skipped[:5],
    }


def main():
    ap = argparse.ArgumentParser(description="LabelMe 多边形标注转 COCO 格式")
    ap.add_argument("--data-dir", default="data", help="LabelMe json 所在根目录")
    ap.add_argument("--output", default="data/annotations/labelme_coco.json",
                    help="输出 COCO json 路径")
    ap.add_argument("--supercategory", default="tongue")
    ap.add_argument("--limit", type=int, default=None, help="只处理前 N 个（试跑用）")
    args = ap.parse_args()

    result = convert(args.data_dir, args.output, args.supercategory, args.limit)
    print(f"[labelme2coco] 输出: {result['output']}")
    print(f"  图片 {result['images']} 张 | 标注 {result['annotations']} 个 | 跳过 {result['skipped']} 个")
    print(f"  类别({len(result['categories'])}): {result['categories']}")
    if result["skip_samples"]:
        print(f"  跳过样例: {result['skip_samples']}")


if __name__ == "__main__":
    main()
