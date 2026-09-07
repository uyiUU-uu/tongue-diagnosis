# -*- coding: utf-8 -*-
"""
YOLO 检测标注（归一化 txt）→ COCO 格式转换

YOLO 的 txt 是「归一化中心点 + 宽高」：class_id cx cy w h（全部 0~1），
COCO 需要「绝对像素左上角 + 宽高」：[x_min, y_min, w, h]。
因此必须读取原图获取真实宽高才能反归一化。

用法:
    python scripts/yolo2coco.py --dataset-dir datasets/tongue_detect
    python scripts/yolo2coco.py --dataset-dir datasets/tongue_detect --split val
    python scripts/yolo2coco.py --dataset-dir datasets/tongue_detect --split all
"""
import argparse
import json
from pathlib import Path

IMG_EXTS = (".jpg", ".jpeg", ".png")


def load_names(dataset_dir: Path):
    """从 data.yaml 读取类别名映射 {id: name}"""
    for cand in ("tongue_detect.yaml", "data.yaml", "dataset.yaml"):
        p = dataset_dir / cand
        if p.exists():
            try:
                import yaml
                data = yaml.safe_load(p.read_text(encoding="utf-8"))
                names = data.get("names")
                if names:
                    return {int(k): v for k, v in names.items()}
            except Exception:
                pass
    return {}


def find_image(images_dir: Path, stem: str):
    for ext in IMG_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def image_size(path: Path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None, None


def convert(dataset_dir: str, output: str, split: str = "train") -> dict:
    dataset_dir = Path(dataset_dir)
    names = load_names(dataset_dir)
    if not names:
        raise SystemExit(f"未能在 {dataset_dir} 找到类别定义（tongue_detect.yaml 的 names）")

    splits = ["train", "val"] if split == "all" else [split]

    images, annotations = [], []
    img_id = ann_id = 0
    missing_img = []

    for sp in splits:
        labels_dir = dataset_dir / "labels" / sp
        images_dir = dataset_dir / "images" / sp
        if not labels_dir.exists():
            print(f"[警告] 标签目录不存在，跳过: {labels_dir}")
            continue

        for txt in sorted(labels_dir.glob("*.txt")):
            img_path = find_image(images_dir, txt.stem)
            if img_path is None:
                missing_img.append(str(txt))
                continue
            w, h = image_size(img_path)
            if not w or not h:
                missing_img.append(str(txt))
                continue

            img_id += 1
            images.append({
                "id": img_id,
                "file_name": f"images/{sp}/{img_path.name}",
                "width": w,
                "height": h,
            })

            for line in txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = (float(x) for x in parts[1:5])

                # 归一化 → 绝对像素
                x_abs, y_abs = cx * w, cy * h
                w_abs, h_abs = bw * w, bh * h
                x_min = max(0.0, x_abs - w_abs / 2)
                y_min = max(0.0, y_abs - h_abs / 2)

                ann_id += 1
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,  # COCO 类别 id 从 1 开始
                    "bbox": [round(x_min, 2), round(y_min, 2),
                             round(w_abs, 2), round(h_abs, 2)],
                    "area": round(w_abs * h_abs, 2),
                    "iscrowd": 0,
                    "segmentation": [],  # YOLO 只有矩形框，无多边形
                })

    categories = [{"id": cid + 1, "name": names[cid], "supercategory": "tongue"}
                  for cid in sorted(names)]

    coco = {
        "info": {
            "description": "Tongue detection dataset (YOLO -> COCO)",
            "source_dir": str(dataset_dir),
            "split": split,
            "note": "YOLO 仅含矩形框，segmentation 为空",
        },
        "licenses": [{"id": 1, "name": "unknown"}],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output": str(out),
        "images": len(images),
        "annotations": len(annotations),
        "categories": [c["name"] for c in categories],
        "missing_images": len(missing_img),
        "missing_samples": missing_img[:5],
    }


def main():
    ap = argparse.ArgumentParser(description="YOLO 检测标注转 COCO 格式")
    ap.add_argument("--dataset-dir", default="datasets/tongue_detect")
    ap.add_argument("--output", default=None,
                    help="默认 datasets/tongue_detect/annotations/<split>.json")
    ap.add_argument("--split", default="train", choices=["train", "val", "all"])
    args = ap.parse_args()

    if args.output is None:
        args.output = f"{args.dataset_dir}/annotations/{args.split}.json"

    r = convert(args.dataset_dir, args.output, args.split)
    print(f"[yolo2coco] 输出: {r['output']}")
    print(f"  图片 {r['images']} 张 | 标注 {r['annotations']} 个 | 缺图 {r['missing_images']} 个")
    print(f"  类别: {r['categories']}")
    if r["missing_samples"]:
        print(f"  缺图样例: {r['missing_samples']}")


if __name__ == "__main__":
    main()
