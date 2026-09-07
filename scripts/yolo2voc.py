# -*- coding: utf-8 -*-
"""
YOLO 检测标注（归一化 txt）→ PASCAL VOC xml 转换

每张图生成一个 xml（VOC 惯例），bbox 为绝对像素的 xmin/ymin/xmax/ymax。
复用 yolo2coco 的读取与反归一化逻辑，避免重复实现。

用法:
    python scripts/yolo2voc.py --dataset-dir datasets/tongue_detect
    python scripts/yolo2voc.py --dataset-dir datasets/tongue_detect --split all
"""
import argparse
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom

from yolo2coco import load_names, find_image, image_size  # 同目录复用


def _add_text(parent, tag, text):
    el = SubElement(parent, tag)
    el.text = str(text)
    return el


def build_voc_xml(img_path: Path, width: int, height: int, objects: list) -> str:
    """构造 VOC xml 字符串，objects: [{name, xmin, ymin, xmax, ymax}]"""
    root = Element("annotation")
    _add_text(root, "folder", img_path.parent.name)
    _add_text(root, "filename", img_path.name)
    _add_text(root, "path", str(img_path))
    source = SubElement(root, "source")
    _add_text(source, "database", "Unknown")
    size = SubElement(root, "size")
    _add_text(size, "width", width)
    _add_text(size, "height", height)
    _add_text(size, "depth", 3)
    _add_text(root, "segmented", 0)

    for obj in objects:
        o = SubElement(root, "object")
        _add_text(o, "name", obj["name"])
        _add_text(o, "pose", "Unspecified")
        _add_text(o, "truncated", 0)
        _add_text(o, "difficult", 0)
        bbox = SubElement(o, "bndbox")
        _add_text(bbox, "xmin", obj["xmin"])
        _add_text(bbox, "ymin", obj["ymin"])
        _add_text(bbox, "xmax", obj["xmax"])
        _add_text(bbox, "ymax", obj["ymax"])

    rough = tostring(root, encoding="utf-8")
    return minidom.parseString(rough).toprettyxml(indent="  ", encoding="utf-8").decode("utf-8")


def convert(dataset_dir: str, output_dir: str, split: str = "train") -> dict:
    dataset_dir = Path(dataset_dir)
    names = load_names(dataset_dir)
    if not names:
        raise SystemExit(f"未能在 {dataset_dir} 找到类别定义")

    splits = ["train", "val"] if split == "all" else [split]
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    written = 0
    obj_count = 0
    missing = []

    for sp in splits:
        labels_dir = dataset_dir / "labels" / sp
        images_dir = dataset_dir / "images" / sp
        if not labels_dir.exists():
            print(f"[警告] 标签目录不存在，跳过: {labels_dir}")
            continue

        xml_dir = out_root / sp
        xml_dir.mkdir(parents=True, exist_ok=True)

        for txt in sorted(labels_dir.glob("*.txt")):
            img_path = find_image(images_dir, txt.stem)
            if img_path is None:
                missing.append(str(txt))
                continue
            w, h = image_size(img_path)
            if not w or not h:
                missing.append(str(txt))
                continue

            objects = []
            for line in txt.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh = (float(x) for x in parts[1:5])

                x_c, y_c = cx * w, cy * h
                w_abs, h_abs = bw * w, bh * h
                x_min = max(0.0, x_c - w_abs / 2)
                y_min = max(0.0, y_c - h_abs / 2)
                x_max = min(float(w), x_c + w_abs / 2)
                y_max = min(float(h), y_c + h_abs / 2)

                objects.append({
                    "name": names.get(cls_id, f"class_{cls_id}"),
                    "xmin": int(round(x_min)),
                    "ymin": int(round(y_min)),
                    "xmax": int(round(x_max)),
                    "ymax": int(round(y_max)),
                })

            if not objects:
                continue

            xml_str = build_voc_xml(img_path, w, h, objects)
            (xml_dir / f"{txt.stem}.xml").write_text(xml_str, encoding="utf-8")
            written += 1
            obj_count += len(objects)

    return {
        "output_dir": str(out_root),
        "xml_files": written,
        "objects": obj_count,
        "categories": [names[k] for k in sorted(names)],
        "missing": len(missing),
        "missing_samples": missing[:5],
    }


def main():
    ap = argparse.ArgumentParser(description="YOLO 检测标注转 PASCAL VOC xml")
    ap.add_argument("--dataset-dir", default="datasets/tongue_detect")
    ap.add_argument("--output-dir", default=None,
                    help="默认 datasets/tongue_detect/annotations/voc")
    ap.add_argument("--split", default="train", choices=["train", "val", "all"])
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = f"{args.dataset_dir}/annotations/voc"

    r = convert(args.dataset_dir, args.output_dir, args.split)
    print(f"[yolo2voc] 输出目录: {r['output_dir']}")
    print(f"  xml {r['xml_files']} 个 | 目标框 {r['objects']} 个 | 缺图 {r['missing']} 个")
    print(f"  类别: {r['categories']}")
    if r["missing_samples"]:
        print(f"  缺图样例: {r['missing_samples']}")


if __name__ == "__main__":
    main()
