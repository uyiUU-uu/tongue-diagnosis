# 项目优化实施记录

开始日期：2026-10-08，部署验证完成于 2026-10-09。项目：`D:\Tongue_diagnosis-main\Tongue_diagnosis`。

已落实原检查报告中的 17 项代码修复，并补充推理性能、部署可移植性和回归验证。保留原有未提交修改，未覆盖部署模型权重。所有账号、数据库、备份和聊天复现使用独立临时数据；真实权重评估仅读取已有模型与训练图片。

## 原问题与修复对应

| 原序号 | 问题 | 已实现行为 | 主要验证 |
|---|---|---|---|
| 1 | 图片跨账号可读 | `image_assets` 在上传时登记归属，原图及三类产物按账号读取；无法确定归属的旧图拒绝访问 | 两账号、未落历史上传、所有图片种类、旧图迁移 |
| 2 | 异常池泄露所有账号 | 列表、统计按当前账号成员筛选 | 两账号数据隔离 |
| 3 | 空成员问诊越权 | 服务端读取活跃成员范围；空范围禁止数据工具调用，移除默认成员 1 | 空范围不调用工具、非法成员拒绝 |
| 4 | 删除成员转移历史 | 删除改为软归档，历史保留原成员和账号；新诊断及档案编辑只接受活跃成员 | 归档后历史可读、原归属保持 |
| 5 | WAL 备份丢已提交记录 | SQLite backup API 建立一致快照，完整性校验后原子替换 | 每日及完整备份恢复 WAL 中记录 |
| 6 | Docker COPY 源文件缺失 | 删除无用 `start.py` COPY；补充版本、headless 依赖及权重筛选 | 文件检查；实际构建状态见下文 |
| 7 | 检测契约不一致 | 统一 `boxes/bbox`、实际宽高；融合、空间判断和诊断提示使用同一契约 | 使用真实 DetectionResult 类型验证 |
| 8 | 检测红蓝通道颠倒 | YOLO 直接接收 PIL RGB，并使用明确设备 | 输入契约、真实权重检测 |
| 9 | 阴性标签当阳性 | 统一原始标签与精确枚举，同一体质引擎供报告、Agent、回退和安全提示使用 | 36 种特征组合、异常标签、阴性提醒 |
| 10 | CPU 训练崩溃 | 使用禁用状态 GradScaler；普通、Mixup、CutMix 分支均可训练 | 临时模型在 CPU 完成训练并保存 |
| 11 | 旧表单覆盖新成员 | 档案绑定实际加载 ID；加载时禁保存，切成员刷新并丢弃过期响应 | 桌面、移动、独立档案页面原始函数 |
| 12 | 聊天成员错位 | 发送顶层 `member_id`；服务端绑定诊断历史与成员；切成员清理诊断和聊天历史 | 两成员切换、历史来源由服务器重建 |
| 13 | 用户文本注入 HTML | 公共转义助手，姓名、健康关注、历史建议和来源摘要安全渲染 | 恶意标签按文本显示 |
| 14 | 问诊引用串线 | 每次回答使用独立 service；来源分支重置，互动 RAG 写回来源 | 交错响应、早返回、来源卡片及摘要 |
| 15 | 无鉴权聊天报错 | 本地调试路径初始化用户与成员范围 | WebSocket 真实路由用例 |
| 16 | 部分标注整批丢弃 | 仅通过 `labels >= 0` 掩码计数，修复缺失标签 Mixup 配对 | `[0,-1,-1,-1]` 有效样本保留 |
| 17 | 验证随机增强 | 相同源图分组索引、独立确定性验证数据视图 | 重复张量一致、同源图不跨集合 |

归档后可读取所属账号的历史，但成员 1 保留原有不可归档约束。旧图片迁移只接受历史/推理记录可唯一确定的账号，不推测无人关联文件的所有者。

## 额外优化

- 常规推理复用分类原图和翻转概率，由四次分类前向减少为两次；Grad-CAM 的层选择缓存，默认 HTTP 请求不生成热力图。
- 响应默认使用受保护图片 URL，PIL 产物直接保存，跳过 base64 编码、解码和返回。`generate_gradcam` 与 `include_images` 独立控制。
- 推理返回 `member_id/history_id/request_id`；配置关闭结果持久化时不写历史或推理记录。
- 文件大小采用有界读取；接口实际返回 413/422/429/504。超时后等实际线程完成才归还槽位，避免后台工作无限排队。
- `/api/v1/ready` 检查数据库、权重和已加载模型，返回 200/503；Docker 和启动脚本使用就绪探针。
- 启动脚本选择显式解释器、项目虚拟环境或可用 conda/PATH，日志在项目目录；移除强制重复 OpenMP 放行与 Ollama 硬编码模型目录。
- 聊天异常返回公共错误及 `done`，连接可继续使用；否定词只影响当前子句。请求实例不创建动态 ContextVar，避免长连接上下文保留来源状态。
- 桌面、移动、Demo 和 Streamlit 均适配登录、成员归属与图片 URL。热力图通过勾选生成。
- 训练、独立评估与阈值工具共用 softmax 概率 TTA 和二分类决策；验证种子与训练随机种子独立，评估读取检查点划分种子。
- 三种子工具支持固定验证划分、独立实验权重、执行和汇总均值/标准差/逐类指标，已生成 7/42/2024、固定验证种子 42 的计划。
- CI 使用 Python 3.13、锁定 CPU 依赖、`pip check`、完整 API 回归与 Node/Streamlit 回归。开发依赖补充 tensorboard，PyTorch 最低版本调整为 2.3。

## 验证结果

本机 Python 3.13，Torch 2.13.0+cu132，Torchvision 0.28.0+cu132。

- `python -m pytest api/tests/ -q`：**171 passed，1 skipped，15.58 秒**。跳过项为合成全图掩码无法验证的真实无舌体拒诊场景；现有 Starlette/httpx 弃用警告 1 项。
- `node scripts/test_frontend_state.cjs --streamlit`：退出 0。执行各页面完整启动脚本和关键原始函数；Streamlit AppTest 验证登录、选择所属成员、退出。网络请求均模拟。
- API、src、scripts、web 共 **102 个 Python 文件** AST 解析通过；CI YAML 解析通过；按 Windows CRLF 规则检查差异空白通过。
- 不涉及真实浏览器的端到端操作；Node 使用模拟 DOM，Streamlit 使用 AppTest。
- 真实权重完整 API 烟雾通过：独立临时账号登录、成员选择、默认分析 200、响应 2937 字节，返回成员/历史/请求 ID；原图/分割/检测 URL 均鉴权 200、匿名 401，图片可解码；历史列表与详情 200。黑色合成图舌体面积 0%，返回 422 且不新增历史。就绪探针正常 200，将运行时权重目录指向不存在的临时目录时返回 503。临时库、图片、备份已清理，真实权重保持原状。数据：[真实 API 烟雾](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/real_api_smoke.json)。

## 真实权重性能基线

设备：NVIDIA GeForce RTX 5060 Laptop GPU，8150 MiB。相同四张数据集图片，各预热一次、重复五次，CUDA 同步计时。两组均关闭 base64；只切换 Grad-CAM。比较分类类别、置信度、拒诊结果和检测框数，四图全部一致。

| 指标 | 关闭 Grad-CAM | 开启 Grad-CAM |
|---|---:|---:|
| P50 | 163.998 ms | 328.741 ms |
| P95 | 247.345 ms | 392.246 ms |
| 峰值已分配显存 | 152.6 MiB | 304.4 MiB |
| 峰值保留显存 | 176 MiB | 334 MiB |

此计时是 `InferenceService.predict`，不含 HTTP、磁盘保存和浏览器展示；不能直接视为完整请求时延或 CPU 部署时延。

数据：[关闭热力图](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/bench_no_gradcam.json)、[开启热力图](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/bench_gradcam.json)。

## 当前权重评估与后续实验

修正后的源图分组验证集共 3727 张；任务有效标注数分别为 1381/2586/1904/1725。使用共享 TTA 与当前线上阈值，平均任务准确率为 **78.26%**。

| 任务 | 准确率 | Macro F1 |
|---|---:|---:|
| 舌色 | 80.88% | 79.86% |
| 苔色 | 80.39% | 76.25% |
| 裂纹 | 90.07% | 88.22% |
| 齿痕 | 61.68% | 61.65% |

齿痕当前阈值 0.37，阳性召回率 94.07%、精确率 46.99%，表明误报仍需进一步训练和阈值研究。此次未改变阈值、未执行三轮 80 epoch 长训练、未替换部署权重，不能据这些代码修复宣称模型准确率提高。旧权重缺少完整训练种子及划分元数据，本次重评是诊断基线，不能证明独立测试集上的泛化效果。

数据：[逐类指标与混淆矩阵](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/evaluation_current_weights.json)、[固定验证集三种子计划](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/multiseed/plan.json)。可复现命令见 [README](D:/Tongue_diagnosis-main/Tongue_diagnosis/README.md)。

## 部署验证

Docker Desktop 已启动。排除了历史训练权重；镜像只携带 `best_unet.pth`、`best_multitask.pth` 与可选 `best_detect.pt`。原 Python 3.11 与锁定 NumPy 2.5.1 不兼容，镜像及 CI 已调整为 Python 3.13。

**实际构建通过。** Docker Hub 认证服务曾连接超时，改用 Docker Official Images 的官方 ECR 镜像源完成构建（基础镜像 digest `sha256:bf44cdfcb76cd3b41e879bc058fc37ec5872002ccfde7fcb765e218cde0cd79c`）。镜像为 `tongue-app:optimization-check`，最终 manifest digest 为 `sha256:0bf4775ae3d943b6f99d24b83ac34cda3c79c49f75f154ef9a725cd2f4696bc2`。镜像补入 CLI 脚本，以支持完整回归和实验工具。

Linux CPU 容器烟雾验证通过：`pip check` 无破损依赖；镜像仅有三个在线权重；真实 U-Net/分类/YOLO 均加载，ready 200、页面及公共前端助手 200、登录和分析 200；默认响应 2936 字节，无 base64、无热力图；原图/分割/检测均鉴权 200、匿名 401。容器使用独立临时数据库和只读数据集图片挂载，结束后自动删除容器及测试数据，不连接主机用户数据库。

最终镜像内完整 API 回归：**171 passed，1 skipped，14.67 秒**。另有同一项现有 Starlette/httpx 弃用警告。数据：[容器烟雾结果](D:/Tongue_diagnosis-main/Tongue_diagnosis/outputs/inference_optimization_20261008/container_smoke.json)。

版本依据：[NumPy 2.5.1 最低 Python 版本](https://pypi.org/project/numpy/2.5.1/)、[Ultralytics 官方 headless 包](https://docs.ultralytics.com/quickstart/#headless-server-installation)、[PyTorch 2.3 AMP](https://docs.pytorch.org/docs/2.3/amp.html)、[Torch/Torchvision 配对](https://pytorch.org/get-started/previous-versions/)。
