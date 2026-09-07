# 数据集说明（DATASET.md）

> 本文件是数据集的**唯一真相源**。类别定义、目录约定、标注规范、转换方式一律以本文为准。
> 代码中的类别定义（`configs/*.json`、`inference_service.py`）应与本文保持一致；若不一致，以本文为准并同步修改代码。

---

## 一、总览：项目存在三套标签体系

本项目的标注数据按**粒度**分为三套，各自服务不同的任务，**互不打通**：

| 体系 | 粒度 | 格式 | 文件数 | 类别数 | 用途 |
|---|---|---|---:|---:|---|
| **A** | 整体舌象类型 | LabelMe 多边形 json | 2460 | 6 | 舌象类型识别 |
| **B** | 局部病灶 | YOLO 矩形框 txt | 23131 | 4 | 病灶检测（现役） |
| **C** | 四维属性 | 文件夹即标签 | — | 3+3+2+2 | 多任务分类（现役） |

> ⚠️ 三套体系的类别**没有映射关系文档**，这是当前数据集最大的结构性问题，详见 [第五节「已知裂缝」](#五已知裂缝与限制)。

---

## 二、体系 A · LabelMe 多边形（整体舌象类型）

**位置**：`data/<类别目录>/*.json`（图片为同名 `.jpg`）

| 字段 | 值 |
|---|---|
| 标注工具 | LabelMe 3.16.7 |
| 形状类型 | `polygon`（全部） |
| 图片尺寸 | 512 × 512 |
| 标注总数 | 2460 |

**类别与数量**

| 类别名（目录名） | json 数 |
|---|---:|
| `red tongue yellow fur thick greasy fur` | 770 |
| `The red tongue is thick and greasy` | 549 |
| `black tongue coating` | 420 |
| `purple tongue coating` | 350 |
| `The white tongue is thick and greasy` | 291 |
| `map tongue coating` | 80 |

**json 结构**（已忽略体积庞大的 `imageData` 字段）

```json
{
  "version": "3.16.7",
  "imagePath": "black tongue coating_1.jpg",
  "imageHeight": 512,
  "imageWidth": 512,
  "shapes": [
    {"label": "black tongue coating", "shape_type": "polygon",
     "points": [[195.2, 148.1], [106.8, 181.0], ...]}   // 28 个顶点
  ]
}
```

---

## 三、体系 B · YOLO 矩形框（局部病灶）

**位置**：`datasets/tongue_detect/`

```
datasets/tongue_detect/
├── tongue_detect.yaml     # 类别定义
├── images/{train,val}/
└── labels/{train,val}/
```

| 项 | train | val |
|---|---:|---:|
| 标签文件 | 12190 | 10941 |
| 标注框 | 30119 | 27829 |

**类别定义**（`tongue_detect.yaml`）

| id | 名称 | 中文 |
|:--:|---|---|
| 0 | `crack` | 裂纹 |
| 1 | `indent` | 齿痕 |
| 2 | `petechiae` | 瘀斑 |
| 3 | `abnormal_coating` | 异常苔色 |

**txt 格式**（归一化中心点 + 宽高，每行一个框）

```
class_id  cx  cy  w  h        # 全部 0~1，需乘图片宽高反归一化
3  0.424528  0.575130  0.764151  0.683938
```

---

## 四、体系 C · 文件夹即标签（四维属性）

多任务分类（EfficientNet-B0，四个分类头）使用**目录名即标签**，无独立标注文件。

| 维度 | 目录 | 类别（= 子目录名） |
|---|---|---|
| 舌色 color | `data/tongue_color/` | `crimson`(0) / `red`(1) / `white`(2) |
| 苔色 coated | `data/tongue_coated/` | `nocoated`(0) / `white`(1) / `yellow`(2) |
| 裂纹 crack | `data/tongue_crack/` | `crack`(0) / `normal`(1) |
| 齿痕 indent | `data/tongue_indent/` | `indentation`(0) / `normal`(1) |

带 `_seg` 后缀的目录（如 `tongue_color_seg/`）为**分割后**版本，实际训练使用。

**类别 id 定义位置**（⚠️ 三处重复，改一处必须改全）

1. `configs/color.json` 等 4 个文件 —— 训练时读取
2. `inference_service.py` 的 `TASK_LABELS` —— 推理时映射 id → 英文名
3. `inference_service.py` 的 `DISPLAY_MAP` —— 英文名 → 中文显示名

> 若三处不一致，模型输出的类别 id 会对应到错误名称，**不报错但结果全错**。

---

## 五、已知裂缝与限制

### 裂缝 1 · `black tongue coating` 在分类体系中无对应（**高优先级**）

体系 A 有 420 个精标的黑苔多边形样本，但体系 C 的 `coated` 维度只有
`nocoated` / `white` / `yellow`，**没有 `black`**。

**后果**：这 420 个样本无法进入分类模型训练。

**处理建议**（三选一，需中医专业人士确认）：
1. 在 `coated` 增加 `black` 类别（需重新平衡数据、重训分类头）
2. 将 `black tongue coating` 映射到 `abnormal_coating`（体系 B 已有该概念，语义最接近）
3. 暂时搁置，在文档中标注为未使用数据

### 裂缝 2 · A 与 B 粒度不同，无映射

- A 是「整体舌象诊断类型」（6 类）
- B 是「局部病灶」（4 类）

两者属于不同维度，理论上可以构建「先定舌象类型 → 再检测病灶」的两级模型，但目前无映射表。

### 裂缝 3 · 图像分辨率偏低

| 来源 | 实测分辨率 |
|---|---|
| 体系 A（分类图） | 512 × 512 |
| 体系 B（检测图） | 152×190 ~ 512×433 |

不符合「高分辨率源图像」标准，且已是裁剪/压缩产物，原始采集图是否已丢失**需核实**。

### 限制 · 类别不均衡

`coated` 维度中 `yellow` 样本极少（业务库 history 中仅 1/26），模型对该类判别力弱。

---

## 六、标注格式转换

三个转换脚本建立「**LabelMe 源头 → 消费格式**」的自动化管道：

```
标注员 → [LabelMe 源头] → 转换脚本 → YOLO / COCO / VOC
              ↑                            │
              └──── 发现标错，回改 ←───────┘
```

**为什么保留多种格式**

| 格式 | 不可替代的理由 | 消费者 |
|---|---|---|
| LabelMe | 唯一带多边形、标注迭代的源头 | labelme 工具、标注员 |
| YOLO | 最快，现役检测训练在用 | ultralytics |
| COCO | 学术事实标准，**唯一能带 segmentation** | MMDetection / Detectron2 / Mask R-CNN |
| VOC | 经典教程与部分评测的硬要求 | 老代码、比赛 |

### 用法

```bash
cd Tongue_diagnosis

# 1. LabelMe 多边形 → COCO（保留 segmentation）
python scripts/labelme2coco.py --data-dir data --output data/annotations/labelme_coco.json

# 2. YOLO → COCO（矩形框）
python scripts/yolo2coco.py --dataset-dir datasets/tongue_detect --split train
python scripts/yolo2coco.py --dataset-dir datasets/tongue_detect --split val

# 3. YOLO → PASCAL VOC
python scripts/yolo2voc.py --dataset-dir datasets/tongue_detect --split train
python scripts/yolo2voc.py --dataset-dir datasets/tongue_detect --split val
```

### 转换产出

| 产物 | 内容 |
|---|---|
| `data/annotations/labelme_coco.json` | 2460 图 / 2460 多边形 / 6 类，**含 segmentation** |
| `datasets/tongue_detect/annotations/train.json` | 12190 图 / 30119 框 |
| `datasets/tongue_detect/annotations/val.json` | 10941 图 / 27829 框 |
| `datasets/tongue_detect/annotations/voc/train/*.xml` | 11361 个 xml |
| `datasets/tongue_detect/annotations/voc/val/*.xml` | 10309 个 xml |

> COCO 的 `category_id` 从 **1** 开始（YOLO 的 `class_id` 从 0 开始，转换时 +1）。
> VOC xml 数量少于 txt 数量，是因为**无目标框的图不生成 xml**（符合 VOC 惯例）。

---

## 七、复现步骤

```bash
# 1. 环境
pip install -r requirements.txt

# 2. 转换标注（按需）
python scripts/labelme2coco.py --data-dir data --output data/annotations/labelme_coco.json

# 3. 训练多任务分类
python -m src.multitask.train

# 4. 训练检测模型（YOLO）
python -m src.detection.train

# 5. 启动服务
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

**可复现性 checklist**（实验记录必填）

- [ ] 数据集版本与来源
- [ ] train/val 切分比例与随机种子（现为 42）
- [ ] 预处理：resize 尺寸、是否裁剪、归一化均值方差
- [ ] 增强参数（见 `src/utils/augment.py`）
- [ ] 模型权重版本 hash

---

## 八、数据来源与许可

| 来源 | 说明 | 许可 |
|---|---|---|
| 体系 A/B 原始舌象图 | 项目自建数据集 | 未明示 |
| 参考数据集 | [btbuIntelliSense/Intelligent-tongue-diagnosis-detection-dataset](https://github.com/btbuIntelliSense/Intelligent-tongue-diagnosis-detection-dataset)（21 类，6719 图，COCO/txt/xml 三格式，通过百度网盘分享） | **许可未明示，使用前须自行核对** |

> ⚠️ 若本项目数据包含上述参考数据集内容，公开发布或发表前**必须**声明来源并取得授权。

---

## 九、维护约定

1. **新增标注**一律用 LabelMe 产出 json（源头），再跑脚本导出消费格式，**不要手工编辑 YOLO/COCO/VOC 产物**。
2. **修改类别**必须同步更新：本文 + `configs/*.json` + `inference_service.py` + `tongue_detect.yaml`。
3. **每次数据变更后**重跑转换脚本，并更新本文的数量统计表。
