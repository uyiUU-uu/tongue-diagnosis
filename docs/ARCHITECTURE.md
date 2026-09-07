# 舌望家康 · 架构说明

> 目的：给接手者一张项目地图——系统怎么组织、一次诊断的数据怎么流动、关键设计为什么这样定。
> 配套文档：`docs/DATASET.md`（数据集与标注）、`README.md`（使用与接口）。

---

## 1. 系统定位

**问题**：中医舌诊（色象检测）依赖医生主观经验，缺少客观可量化的辅助工具。

**方案**：基于深度学习的三级流水线——**舌体分割（U-Net）→ 多任务分类（EfficientNet-B0，四维）→ 局部病灶检测（YOLO）+ 规则引擎诊断**，输出结构化的中医诊断建议，并给出可解释的分割图/热力图。

**形态**：本地优先的 FastAPI 单体服务，浏览器访问（桌面/移动/H5），数据存本机（`D:/本地数据库`），不上云。

---

## 2. 总体架构

```
┌──────────────────────────────────────────────────────────────────┐
│  前端 (web/*.html 单文件)                                          │
│  桌面 desktop · 移动 mobile · 历史 history · 家庭 family · 档案 profile │
└──────────────┬───────────────────────────────────────────────────┘
               │ HTTP (multipart 上传 / JSON)
┌──────────────▼───────────────────────────────────────────────────┐
│  FastAPI 入口 (api/main.py)                                       │
│  路由分组: tongue / profile / chat / knowledge / anomaly          │
│  全局异常处理 · CORS · /uploads 静态(指向 D:/本地数据库/images/original) │
└───────┬───────────────────────────────┬──────────────────────────┘
        │ 依赖注入                        │
┌───────▼───────────────────────────┐  ┌─▼─────────────────────────────┐
│  api/services 业务服务层           │  │  src/ 模型与算法（训练态/推理态共用）│
│  ├ inference_service  编排器       │  │  ├ segmentation  U-Net         │
│  ├ classification     4维分类推理   │  │  ├ multitask     EfficientNet  │
│  ├ postprocess        融合+齿痕增强  │  │  ├ detection     YOLO          │
│  ├ model_manager      模型单例/GPU  │  │  ├ datasets      数据加载       │
│  ├ diagnosis_engine   33条规则引擎  │  │  ├ utils         transforms等   │
│  ├ database           SQLite 数据层 │  │  └ models        模型定义       │
│  ├ knowledge_base     古籍知识库     │  │
│  ├ llm_service        本地LLM(可选)  │  │  scripts/  标注转换·基准·工具
│  └ agent_tools        LLM 工具       │  │  configs/  类别 id 定义(4 json)
└────────────────────────────────────┘  └──────────────────────────────┘
        │ 读/写                            │ 读（加载权重）
┌───────▼───────────────────────┐   ┌─────▼──────────────────────────┐
│  D:/本地数据库 (api.config)     │   │  weights/                      │
│  ├ tongue_health.db   SQLite   │   │  ├ segmentation/best_unet.pth   │
│  ├ images/            全量落盘  │   │  ├ multitask/best_multitask.pth │
│  ├ logs/app.log       运行日志  │   │  └ detection/best_detect.pt     │
│  └ archive/           归档     │   └─────────────────────────────────┘
└────────────────────────────────┘
```

**分层原则**：`api/routers` 只做 HTTP 编排；`api/services` 承载业务逻辑（可单测）；`src/` 承载模型与算法（与 FastAPI 解耦，训练/推理共用）；数据只落在 `D:/本地数据库`。

---

## 3. 一次诊断的数据流

以 `POST /api/v1/tongue/analyze` 为例：

```
用户上传舌照
  │ ① _validate_image 校验（magic bytes + 大小）
  ▼
② load_image_from_bytes  字节→PIL，应用 EXIF 方向
  ▼
③ ModelManager 预加载（U-Net / EfficientNet / YOLO，cuda:0，单例）
  ▼
④ InferenceService.predict() —— 编排（inference_service.py）
  ├─ a. preprocess_tongue_image：质量控制(assess_quality) → 分割(U-Net) → 裁剪舌体
  │      · 无舌体 / 质量过差 / 分割异常 → 抛 NoTongueDetected 等错误
  ├─ b. classification.classify：4 维分类（color/coated/crack/indent）
  │      · 默认 TTA（原图+水平翻转 softmax 平均）
  │      · 二分类走 F1 优化阈值（crack .58 / indent .37），多分类 argmax
  ├─ c. detector.predict：YOLO 检病灶（裂纹/齿痕/瘀斑/异常苔色）
  ├─ d. postprocess.fuse_with_detection：分类↔检测交叉验证（一致提升/冲突惩罚+conflict标志）
  ├─ e. postprocess.enhance_indent_prediction：齿痕置信度增强（TTA稳定性+空间约束）
  ├─ f. Grad-CAM：4 任务加权热力图（加锁防并发 backward）
  └─ g. 组装 InferenceResult（含 3 张 base64 图）
  ▼
⑤ diagnosis_engine：33 条规则匹配 → 中医健康报告（含体质/建议/警示分级）
  ▼
⑥ 数据资产落盘（try 包住，失败不影响主流程）
  ├─ 图片全量落盘：D:/本地数据库/images/{original,segmented,gradcam,detection}/日期/
  ├─ save_history → history 表（业务历史）
  └─ save_inference_record → inference_records 表 + 异常自动入池 anomaly_pool
        · 快照含完整概率分布 probs + tta_diff + conflict（"两个口径"）
        · anomaly_flags 命中稀缺信号时才入池（rejected / tta不稳 / conflict）
  ▼
⑦ 返回 JSON（include_images=false 时省略 3 张 base64，瘦身 183×）
```

**异常数据闭环**（长期目标：针对性再训练）：

```
每次推理 ──> inference_records（完整快照）
                │ 稀缺信号命中
                ▼
            anomaly_pool（pending）
                │ 人工标注 annotate → confirmed
                ▼
            export_anomaly_samples ──> data/train_exports/<task>_<date>/<label>/
                │
                ▼
            record_model_version（dataset_exports → model_versions）
```

---

## 4. 模块目录

| 路径 | 职责 |
|---|---|
| `api/main.py` | FastAPI 入口：lifespan 预加载模型、路由注册、静态挂载、全局异常 |
| `api/routers/` | HTTP 层：`tongue`（诊断）/`profile`（档案历史提醒）/`chat`（LLM 对话）/`knowledge`（知识库+rule_refs）/`anomaly`（异常池·标注·导出·备份） |
| `api/services/inference_service.py` | **编排器**（547 行）：分割→分类→检测→后处理→热力图→组装 |
| `api/services/classification.py` | 4 维分类推理 + 类别映射常量（**唯一来源**） |
| `api/services/postprocess.py` | 分类↔检测融合、齿痕增强（魔法数字→命名常量） |
| `api/services/model_manager.py` | 模型单例加载、GPU 显存管理、优雅停机 |
| `api/services/diagnosis_engine.py` | 33 条诊断规则、体质映射、三级置信度处理 |
| `api/services/database.py` | SQLite：members/history/anomaly_pool/inference_records/… + `conn_ctx` |
| `api/services/knowledge_base.py` | 10 篇中医古籍入库、检索、`rule_refs` 规则引用 |
| `api/services/llm_service.py` | 本地 LLM（Ollama）流式/工具调用（可选链路） |
| `api/services/agent_tools.py` | LLM 可调用的舌诊分析工具 |
| `api/schemas/responses.py` | ClassificationResult / DiagnosisReport 等数据类 |
| `api/config.py` | pydantic-settings 全局配置（`TONGUE_` 前缀可覆盖） |
| `api/logging_config.py` | 统一日志（控制台 + `D:/本地数据库/logs/app.log`） |
| `src/` | 模型定义与训练态代码（segmentation/multitask/detection/datasets/utils） |
| `scripts/` | `labelme2coco` `yolo2coco` `yolo2voc` 标注转换 / `bench_inference` 推理基准 / 数据平衡、伪标签 |
| `configs/*.json` | 各分类任务类别 id（color/coated/crack/indent） |
| `web/*.html` | 单文件前端页面 |
| `docs/` | DATASET.md（数据集）、ARCHITECTURE.md（本文件）、Cloudflare 隧道指南 |

---

## 5. 数据存储（`D:/本地数据库`，见 config `data_root`）

```
D:/本地数据库/
├── tongue_health.db        SQLite（9 张业务表 + profile）
├── images/
│   ├── original/   原图（/uploads 静态挂载指向此处）
│   ├── segmented/  分割舌体图      ← 每次推理全量落盘
│   ├── gradcam/    热力图
│   └── detection/  检测标注图
├── logs/app.log            运行日志（logging 体系）
└── archive/                数据库归档（废弃库、备份）
```

**表清单**（`database.init_db` 幂等建表 + 快路径缓存）：

| 表 | 用途 | 关键字段 |
|---|---|---|
| members | 家庭成员 | id=1 默认成员（删除保护） |
| history | 诊断历史 | 四维结果 + conf + suggestion + rejected |
| knowledge_docs | 古籍知识 | content/citation/source_type |
| rule_refs | 规则↔文献引用 | rule_key/doc_id |
| inference_records | **推理快照** | 完整 probs + tta_diff + conflict + 图片路径 + anomaly_flags |
| anomaly_pool | 异常样本池 | task/anomaly_type/auto_label/human_label/status |
| dataset_exports | 训练导出批次 | path/source_ids |
| model_versions | 模型版本 | version_hash/metrics/is_active |
| profile | 档案页设置 | 单行 |

---

## 6. 关键设计决策（决策日志）

| # | 决策 | 理由 / 代价 |
|---|---|---|
| D1 | **三级流水线**（分割→分类→检测→规则） | 分割提高分类精度；检测弥补分类头对局部病灶的漏判 |
| D2 | 分类报告**两个口径**：top1 置信度 + 完整概率分布 | top1 看不出模型犹豫（如 red .57/crimson .37）；完整 probs 落库供异常分析 |
| D3 | 二分类用 **F1 优化阈值**（crack .58/indent .37）非 0.5 | `threshold_opt.py` 在验证集扫描得到 |
| D4 | 低置信警告阈值**分任务 + 分位数法**（color .48/coated .45/crack .60/indent .55） | 26 条真实数据分位数分析；单一 0.6 会对 3 分类误报 |
| D5 | 推理默认 **TTA**（水平翻转平均） | 舌体左右近似对称；代价是双倍前向 |
| D6 | **异常判据用稀缺信号**（rejected/tta不稳/conflict）而非低置信度 | 低置信在当前模型是常态（96%），作异常无意义 |
| D7 | 数据资产层与业务层解耦（inference_records ⊥ history） | 被拒绝的诊断也要留档，供针对性训练 |
| D8 | `knowledge_docs`/`inference_records` 迁移用 **ALTER 幂等补列** | 支持旧库平滑升级 |
| D9 | 数据库连接：`init_db` 快路径 + `conn_ctx` 上下文 | 消除每次调用重复建表；事务自动 commit/rollback |
| D10 | **否决 FTS5** 全文索引 | 实验证明 SQLite tokenizer 对中文 2 字查询失效（齿痕/黄苔等主流词全部不命中） |
| D11 | 三套标签体系（LabelMe 多边形/YOLO 矩形/文件夹）各有任务归属 | 详情与类别裂缝见 `DATASET.md` |
| D12 | 图片全量落盘到 data_root，仅 DB 存路径 | 便于针对异常样本再训练 |

---

## 7. 配置索引（`api/config.py`）

| 分组 | 关键项 |
|---|---|
| 路径 | `project_root` `weights_dir` `data_root`（默认 `D:/本地数据库`） |
| 设备 | `device`（auto/cpu/cuda）`img_size` |
| 检测 | `detection_conf_threshold`(0.25) `detection_iou`(0.45) |
| 上传 | `max_file_size`(10MB) `allowed_image_types` |
| 推理质量 | `min/max_tongue_area_ratio` `reject_confidence_threshold`(0.3) `task_low_conf_thresholds` |
| 齿痕增强 | `indent_edge_width_ratio`(0.15) `indent_spatial_center_penalty`(0.7) `indent_tta_stability_threshold`(0.3) `indent_min_confidence_after_enhance`(0.25) |
| GPU | `max_concurrent_inference`(2) `gpu_memory_limit_ratio`(0.9) |
| 隐私 | `require_user_consent` `admin_token`（标注/导出鉴权，空则放行） |
| LLM | `llm_base_url`(Ollama) `llm_model` |

---

## 8. 测试与基准

```bash
cd Tongue_diagnosis
python -m pytest api/tests/ -v      # 41 用例（diagnosis规则/图片工具/分类/后处理/database）

python scripts/bench_inference.py --output /tmp/baseline.json   # 固定 4 张图推理基准
python scripts/bench_inference.py --compare <历史基准>            # 重构漂移检测
```

- `api/tests/test_database.py` 用临时库隔离，**不污染真实库**
- `classification`/`postprocess` 测试用 fake 模型，**无需 GPU**

---

## 9. 已知遗留

| 项 | 状态 |
|---|---|
| `agent_tools` 的 LLM 工具链路 | 已修复死引用；完整链路依赖本地 Ollama，默认未启用 |
| `coated` 无 `black` 类 | `black tongue coating`(420 精标) 进不了分类模型，见 `DATASET.md` 裂缝 1 |
| 图像分辨率偏低 | 分类图 500-600px / 检测图 150-512px；原始高分辨率图需核实 |
| TensorFlow 实现 | 无（仅 PyTorch），复现文档已声明 |
| 显式 LLM 知识检索 | 检索仍为 LIKE（10 篇文档规模下足够，见决策 D10） |
