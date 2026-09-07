# 舌望家康 — AI 中医舌象智能诊断

[![tests](https://github.com/uyiUU-uu/tongue-diagnosis/actions/workflows/test.yml/badge.svg)](https://github.com/uyiUU-uu/tongue-diagnosis/actions/workflows/test.yml)

基于 U-Net 舌体分割 + EfficientNet-B0 多任务分类的舌象自动诊断系统。
上传舌照图片，系统自动完成舌体分割、舌色/苔色/裂纹/齿痕四维分类，并给出中医辨证建议。

---

## 一、环境准备

### 1.1 软件要求

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | 3.10+（推荐 3.13） | 通过 conda 环境管理 |
| PyTorch | 2.x | CPU 或 CUDA 均可 |
| conda | 任意版本 | 用于管理隔离环境 |

> 不需要 MySQL、Redis、Node.js、npm。前端是单文件 HTML，由后端直接托管。

### 1.2 安装依赖

本项目依赖的 Python 包已写在 `requirements.txt` 中。使用指定的 conda 环境安装：

```cmd
cd C:\Users\31553\Desktop\Tongue_diagnosis-main\Tongue_diagnosis

:: 用 p3139 环境的 pip 安装（注意路径按实际 conda 安装位置调整）
D:\ProgramData\anaconda3\envs\p3139\python.exe -m pip install -r requirements.txt
```

如果只需要运行 Web 演示（不需要训练），最小依赖如下：

```cmd
D:\ProgramData\anaconda3\envs\p3139\python.exe -m pip install torch torchvision Pillow opencv-python fastapi "uvicorn[standard]" python-multipart pydantic-settings numpy matplotlib
```

---

## 二、模型权重

模型权重文件需要放在以下目录中（项目中已包含）：

```
Tongue_diagnosis/
└── weights/
    ├── segmentation/
    │   └── best_unet.pth          # U-Net 舌体分割权重 (16.5 MB)
    └── multitask/
        └── best_multitask.pth     # 多任务分类权重 (19.3 MB)
```

| 权重文件 | 作用 | 大小 |
|---------|------|------|
| `best_unet.pth` | U-Net 舌体分割，从原图中提取舌体区域 | 16.5 MB |
| `best_multitask.pth` | EfficientNet-B0 多任务分类，同时输出舌色/苔色/裂纹/齿痕四个结果 | 19.3 MB |

如果权重文件缺失，启动时会报错 `FileNotFoundError`，请确认上述文件存在。

---

## 三、启动服务

### 方式一：一键启动脚本（推荐）

双击项目根目录下的：

```
启动舌诊系统.bat
```

脚本会自动检查依赖并启动服务。

### 方式二：命令行启动

```cmd
cd C:\Users\31553\Desktop\Tongue_diagnosis-main\Tongue_diagnosis

:: 清除可能干扰的环境变量
set PYTHONPATH=
set PYTHONHOME=

:: 启动服务（GPU 自动检测，无 GPU 则用 CPU）
D:\ProgramData\anaconda3\envs\p3139\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### 启动成功标志

控制台输出以下信息表示启动成功：

```
[App] 启动中... device=auto
[ModelManager] U-Net loaded from ...best_unet.pth
[ModelManager] MultiTask loaded from ...best_multitask.pth
[ModelManager] All models loaded on cuda   (或 cpu)
[App] 模型加载成功
[App] 启动完成 → http://localhost:8000/docs
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

---

## 四、访问演示页面

### 4.1 前端页面

服务启动后，打开浏览器访问：

> **http://localhost:8000**

这就是前端演示页面，无需单独启动前端服务。页面功能：

1. 拖拽或点击上传舌照图片（JPG/PNG）
2. 点击「开始 AI 分析」
3. 等待数秒，查看分析结果

### 4.2 API 文档

Swagger 交互式 API 文档：

> **http://localhost:8000/docs**

可以在页面上直接测试接口。

### 4.3 手机/局域网访问

确保手机和电脑在同一 WiFi 下，用电脑 IP 访问：

```
http://192.168.x.x:8000
```

查看电脑 IP：`ipconfig`，找到 IPv4 地址。

---

## 五、上传图片后的返回结果

调用 `POST /api/v1/tongue/analyze` 接口，上传一张舌照图片，返回 JSON 如下：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "image_url": "/uploads/20260804/a1b2c3d4.jpg",
    "color": {
      "name": "淡红舌",
      "confidence": 0.7457
    },
    "coated": {
      "name": "黄苔",
      "confidence": 0.8132
    },
    "crack": {
      "name": "无裂纹",
      "confidence": 0.8450
    },
    "indent": {
      "name": "无齿痕",
      "confidence": 0.8471
    },
    "suggestion": "舌淡红，黄舌苔：虚热证，主里证",
    "warnings": [],
    "rejected": false,
    "segmented_image": "iVBORw0KGgo..."
  }
}
```

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `code` | int | 0=成功，400=参数错误，422=校验失败，500=服务器错误 |
| `message` | string | 状态描述 |
| `data.image_url` | string | 上传图片的访问路径，拼接 `http://localhost:8000` 即可直接访问 |
| `data.color` | object | 舌色分类结果，含 `name`（分类名）和 `confidence`（置信度 0~1） |
| `data.coated` | object | 苔色分类结果 |
| `data.crack` | object | 裂纹分类结果 |
| `data.indent` | object | 齿痕分类结果 |
| `data.suggestion` | string | 中医辨证建议文本 |
| `data.warnings` | array | 警告信息列表（如置信度过低时提示人工复核） |
| `data.rejected` | bool | 是否拒绝诊断（图片质量差或未检测到舌体时为 true） |
| `data.segmented_image` | string | 分割裁剪后的舌体图，base64 编码，前端直接渲染为 `<img>` |

### 四个分类维度的可选值

| 维度 | 可选结果 |
|------|---------|
| 舌色 (color) | 淡红舌、淡白舌、红舌、绛舌、青紫舌 |
| 苔色 (coated) | 白苔、黄苔、灰黑苔 |
| 裂纹 (crack) | 无裂纹、有裂纹 |
| 齿痕 (indent) | 无齿痕、有齿痕 |

### 置信度三级处理

| 置信度范围 | 处理方式 |
|-----------|---------|
| ≥ 60% | 正常返回结果 |
| 30% ~ 60% | 返回结果，同时在 `warnings` 中加入「置信度较低，建议人工复核」 |
| < 30% | 返回结果，`rejected` 设为 true，提示诊断不可靠 |

---

## 六、接口列表

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 演示页面（HTML） |
| `/api/v1/health` | GET | 健康检查 |
| `/api/v1/tongue/upload` | POST | 仅上传图片，返回图片 URL |
| `/api/v1/tongue/analyze` | POST | 上传 + 推理 + 返回诊断结果 |
| `/uploads/{path}` | GET | 访问已上传的图片 |
| `/docs` | GET | Swagger API 文档 |

---

## 七、CPU 模式

默认 `device=auto`，有 GPU 用 GPU，没有则自动降级为 CPU。

如需强制使用 CPU（演示环境无 GPU 时），在启动命令前加环境变量：

```cmd
set TONGUE_DEVICE=cpu
D:\ProgramData\anaconda3\envs\p3139\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

或在项目根目录创建 `.env` 文件：

```
TONGUE_DEVICE=cpu
```

CPU 模式下单次推理约 3~5 秒，GPU 模式约 0.3 秒。

---

## 八、常见问题

### Q1: 启动报错 `ModuleNotFoundError: No module named 'fastapi'`

依赖未安装或装到了错误的环境。确保使用正确的 Python 路径：

```cmd
D:\ProgramData\anaconda3\envs\p3139\python.exe -m pip install -r requirements.txt
```

### Q2: 启动报错 `FileNotFoundError: best_unet.pth` 或 `best_multitask.pth`

模型权重文件缺失。请确认 `weights/segmentation/best_unet.pth` 和 `weights/multitask/best_multitask.pth` 两个文件存在且未被重命名。

### Q3: 启动报错 `RuntimeError: CUDA out of memory`

GPU 显存不足。改用 CPU 模式启动：

```cmd
set TONGUE_DEVICE=cpu
```

### Q4: 上传图片后提示「未检测到有效舌体区域」

图片中没有检测到舌体，可能原因：

- 图片不是舌头照片
- 拍摄角度偏差太大，舌体占比过小
- 光线过暗或图片模糊

请重新拍摄清晰的舌部照片，确保伸舌、正面、光线充足。

### Q5: 上传图片后提示「仅支持 JPG/PNG 格式」

系统只接受 `.jpg`、`.jpeg`、`.png` 三种格式。请将图片转换为上述格式后重试。

### Q6: 上传图片后提示「文件过大」

图片超过 10 MB 限制。请压缩图片后重试。

### Q7: 页面能打开但上传后一直转圈

模型正在推理中，CPU 模式约需 3~5 秒。如果超过 30 秒未返回，检查控制台是否有报错信息。

### Q08: 启动报错 `ImportError: cannot import name '...' from 'api...'`

可能是 `PYTHONPATH` 或 `PYTHONHOME` 环境变量被其他程序污染。在启动前清除：

```cmd
set PYTHONPATH=
set PYTHONHOME=
```

### Q9: 端口 8000 被占用

换一个端口启动：

```cmd
D:\ProgramData\anaconda3\envs\p3139\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8080
```

然后访问 `http://localhost:8080`。

### Q10: 手机访问不了

- 确认手机和电脑在同一个 WiFi 网络
- 确认 Windows 防火墙允许 8000 端口入站
- 用 `ipconfig` 确认电脑 IP 地址是否正确

---

## 九、项目结构

```
Tongue_diagnosis/
├── api/
│   ├── main.py                  # FastAPI 应用入口
│   ├── config.py                # 全局配置（设备、路径、阈值）
│   ├── routers/
│   │   └── tongue.py            # 舌诊接口（upload + analyze）
│   ├── services/
│   │   ├── model_manager.py     # 模型加载与单例管理
│   │   ├── inference_service.py # 推理流水线（分割→分类→Grad-CAM→诊断）
│   │   └── diagnosis_engine.py  # 诊断规则引擎（33 条规则，三级置信度）
│   └── schemas/
│       └── responses.py         # 响应数据模型
├── src/
│   ├── segmentation/
│   │   └── inference.py         # U-Net 舌体分割推理
│   ├── multitask/
│   │   └── model.py             # 多任务分类模型（4 个分类头）
│   ├── models/
│   │   └── efficientnet.py      # EfficientNet-B0 主干网络
│   └── utils/
│       ├── grad_cam.py          # Grad-CAM 可解释性可视化
│       └── transforms.py        # 数据预处理与变换
├── weights/
│   ├── segmentation/
│   │   └── best_unet.pth        # U-Net 分割权重 (16.5 MB)
│   └── multitask/
│       └── best_multitask.pth   # 多任务分类权重 (19.3 MB)
├── web/
│   └── demo.html                # 演示页面（单文件，无需构建）
├── uploads/                     # 上传图片存储（自动创建）
├── data/                        # 训练数据集（演示时不需要）
├── requirements.txt             # Python 依赖列表
├── 启动舌诊系统.bat              # 一键启动脚本
└── README.md                    # 本文件
```

---

## 十、技术架构

```
用户上传图片
    │
    ▼
┌──────────────┐
│  EXIF 方向校正  │  自动修正手机拍摄方向
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  U-Net 舌体分割 │  从原图中提取舌体掩码
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  舌体检测校验   │  掩码面积占比 < 5% 则拒绝
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  裁剪 + 缩放    │  256×256 输入
└──────┬───────┘
       │
       ▼
┌──────────────────────┐
│  EfficientNet-B0 多任务  │  同时输出 4 个分类结果
│  ┌────────┐ ┌────────┐ │
│  │ 舌色分类 │ │ 苔色分类 │ │
│  └────────┘ └────────┘ │
│  ┌────────┐ ┌────────┐ │
│  │ 裂纹分类 │ │ 齿痕分类 │ │
│  └────────┘ └────────┘ │
└──────┬───────────────┘
       │
       ▼
┌──────────────┐
│  Grad-CAM 热力图 │  可解释性可视化
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  诊断规则引擎   │  33 条规则匹配 + 三级置信度处理
└──────┬───────┘
       │
       ▼
    返回 JSON
```

---

## 十一、数据集与标注格式

完整的数据集结构、类别映射、标注规范与转换方式见：

> **docs/DATASET.md**（数据集的唯一真相源）

**要点速览**

- 项目含三套标签体系：LabelMe 多边形（6 类舌象类型）、YOLO 矩形框（4 类病灶）、文件夹即标签（四维属性）。
- 支持 YOLO / COCO / VOC / LabelMe 四种格式互转，转换脚本见 `scripts/`：

```bash
python scripts/labelme2coco.py --data-dir data --output data/annotations/labelme_coco.json
python scripts/yolo2coco.py   --dataset-dir datasets/tongue_detect --split train
python scripts/yolo2voc.py    --dataset-dir datasets/tongue_detect --split train
```

**数据来源声明**

本项目参考了开源舌象检测数据集
[btbuIntelliSense/Intelligent-tongue-diagnosis-detection-dataset](https://github.com/btbuIntelliSense/Intelligent-tongue-diagnosis-detection-dataset)
（21 类，6719 张图，COCO/txt/xml 三格式，通过百度网盘分享）。
该数据集**许可未明示**，对外发布或发表前请自行核对授权并声明来源。

