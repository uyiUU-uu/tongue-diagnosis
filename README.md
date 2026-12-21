# 舌望家康 — AI 中医舌象智能诊断

[![tests](https://github.com/uyiUU-uu/tongue-diagnosis/actions/workflows/test.yml/badge.svg)](https://github.com/uyiUU-uu/tongue-diagnosis/actions/workflows/test.yml)

基于 U-Net 舌体分割 + EfficientNet-B0 多任务分类的舌象自动诊断系统。
上传舌照图片，系统自动完成舌体分割、舌色/苔色/裂纹/齿痕四维分类，并给出中医辨证建议。

---

## 一、环境准备

### 1.1 软件要求

| 依赖 | 版本 | 说明 |
|------|------|------|
| Python | 3.12+（推荐 3.13） | 锁定部署版本要求；可使用 venv 或 conda |
| PyTorch | 2.x | CPU 或 CUDA 均可 |
| conda | 任意版本 | 用于管理隔离环境 |

> 运行服务不需要 MySQL、Redis、Node.js、npm。前端 HTML 和脚本由后端直接托管；运行前端回归测试需要 Node.js。

### 1.2 安装依赖

本项目依赖的 Python 包已写在 `requirements.txt` 中。使用指定的 conda 环境安装：

```cmd
cd Tongue_diagnosis

:: 在已经激活的项目虚拟环境中安装
python -m pip install -r requirements.txt
```

安装锁定版本用于复现部署时，可用 `requirements-lock.txt`；其中 CUDA 版 torch 需要对应的安装源。CPU Docker 镜像会单独安装 CPU 版 torch。

```cmd
python -m pip install -r requirements.txt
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
start.bat
```

脚本会自动检查依赖并等待模型就绪。解释器依次取 `TONGUE_PYTHON`、项目 `.venv`、conda 环境及 PATH；日志写入项目 `logs/`。如本机有多个 Python，可先设置 `TONGUE_PYTHON` 指向需要使用的解释器。

启动后请保留 **TongueAPI** 服务窗口：模型加载、图片接收、推理和分析耗时会实时显示，并以 UTF-8 同步保存到 `logs/api_server.log`。启动提示窗口可以关闭；停止服务请在 TongueAPI 窗口按 `Ctrl+C`。服务退出或出错后，窗口会保留退出码和错误信息，按任意键后关闭。若服务已经运行，启动窗口会持续显示已有本地及远程服务日志，按 `Ctrl+C` 只停止查看。两个启动 `.bat` 文件使用 **UTF-8 无 BOM** 编码，请勿另存为 ANSI/GBK。

### 方式二：命令行启动

```cmd
cd Tongue_diagnosis

:: 清除可能干扰的环境变量
set PYTHONPATH=
set PYTHONHOME=

:: 启动服务（GPU 自动检测，无 GPU 则用 CPU）
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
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

### 4.0 首次登录（新增）

系统已启用登录鉴权。首次启动时会自动创建初始管理员账号：

- 用户名默认 `admin`；密码请在 `.env` 中配置 `TONGUE_BOOTSTRAP_PASSWORD`。
- 若未配置，启动日志会打印一个随机生成的初始密码（**仅显示一次**，请立即记录）。
- 浏览器打开页面会自动跳转到 `http://localhost:8000/login` 登录。
- 存量家庭成员与历史数据自动归属初始账号，升级后数据不丢失。
- 业务 API 需要登录；`/api/v1/health`、`/api/v1/ready` 和登录接口公开。
  上传的图片需携带所属账号的登录凭证才能查看，上传后立即登记归属。
- 删除家庭成员采用归档方式，历史记录保留原成员和账号归属；已归档成员不能再诊断或修改档案。
- 管理接口（标注/导出/备份）需额外配置 `TONGUE_ADMIN_TOKEN`，未配置时一律拒绝。

### 4.0.1 从旧版迁移数据（老用户必读）

数据目录默认值已从 `D:/本地数据库` 改为项目内 `local_data/`（可移植、支持 Docker 挂卷）。升级后任选其一：

```bash
# 方式一（推荐）：迁移旧数据到新目录
python scripts/migrate_data.py            # 复制并校验，不删源目录
python scripts/migrate_data.py --dry-run  # 先预览将复制的文件

# 方式二：在 .env 中固定继续使用旧目录
TONGUE_DATA_ROOT=D:/本地数据库
```

若启动日志出现「迁移提醒」，说明检测到旧目录但新库为空。系统每日自动备份 SQLite 到 `<数据目录>/backup/`（保留 7 份）；图片全量备份走管理接口手动触发。

### 4.0.2 Docker 部署

```bash
docker build -t tongue-app .
docker run -d -p 8000:8000 -v tongue_data:/app/local_data \
  -e TONGUE_BOOTSTRAP_PASSWORD=你的初始密码 tongue-app
```

Docker Hub 无法连接时，可使用 Docker Official Images 的 ECR 镜像源：

```bash
docker build --build-arg PYTHON_IMAGE=public.ecr.aws/docker/library/python:3.13-slim -t tongue-app .
```

CPU 推理开箱即用；数据（SQLite/图片/备份/密钥）在 `tongue_data` 卷中，容器升级不丢数据。镜像仅携带当前在线的三个权重，并使用官方 [headless YOLO/OpenCV 包](https://docs.ultralytics.com/quickstart/#headless-server-installation) 免去显示库依赖。可复现环境安装：`pip install -r requirements-lock.txt`。

> `/api/v1/health` 是存活探针，恒返回 200；`/api/v1/ready` 在数据库可读、权重就位且模型已加载时返回 200，否则返回 503。Docker HEALTHCHECK 已使用就绪接口。SQLite 在线备份包含已提交的 WAL 数据，并在替换备份前校验完整性。

#### 多容器部署（PostgreSQL + Redis）

项目提供 `docker-compose.yml` 一键启动 app + PostgreSQL + Redis 三容器，适合多实例/生产部署。所有新配置默认关闭，单容器 SQLite 模式行为与历史完全一致（向后兼容）。

```bash
# 启动（自动叠加 docker-compose.override.yml 本地开发覆盖）
docker compose up -d --build

# 查看状态
docker compose ps

# 部署验证（健康检查 + 持久化）
bash scripts/verify_deployment.sh

# 停止 / 清理
docker compose down
docker compose down -v   # 同时删除数据卷
```

容器编排要点：
- **app**：构建自 Dockerfile，依赖 postgres/redis 健康检查通过后启动；环境变量切换 `TONGUE_DB_ENGINE=postgresql`、`TONGUE_REDIS_ENABLED=true`。
- **postgres**：`postgres:16-alpine`，数据卷 `pg_data` 持久化，`pg_isready` 健康检查。
- **redis**：`redis:7-alpine`，AOF 持久化 + 256MB LRU，数据卷 `redis_data`，`redis-cli ping` 健康检查。
- **override**：本地开发暴露 5432/6379 端口，只读挂载源码便于热改，设置初始密码 `TestPass123!`。

#### PostgreSQL / RDS 切换

默认使用本地 SQLite，切换到 PostgreSQL/RDS 只需配置环境变量：

```bash
TONGUE_DB_ENGINE=postgresql
TONGUE_DB_URL=postgresql://用户:密码@主机:5432/数据库名
TONGUE_DB_POOL_SIZE=5
TONGUE_DB_POOL_MAX_OVERFLOW=10
```

依赖：`pip install 'psycopg[binary]' psycopg_pool`。连接层通过 `DBConnection/DBCursor` 包装类自动适配 SQL 方言（占位符 `?→%s`、`AUTOINCREMENT→SERIAL`、`INSERT OR IGNORE→ON CONFLICT DO NOTHING`、`PRAGMA→information_schema`）。已有 SQLite 数据可经迁移脚本导入：

```bash
python scripts/migrate_to_postgres.py \
  --sqlite local_data/tongue_health.db \
  --pg-url "postgresql://user:pass@localhost:5432/tongue_health"
```

PostgreSQL 备份/恢复依赖 PostgreSQL 客户端工具 `pg_dump` 和 `psql`（需在 `PATH` 中）：

- 备份：`backup_db_only()` / `backup_database()` 调用 `pg_dump --format plain` 生成纯文本 SQL，文件名 `db_YYYYMMDD_HHMMSS.sql`
- 恢复：`restore_db(backup_file, target_db_url)` 调用 `psql --file` 恢复到指定库，**拒绝恢复到与生产库相同的 URL**（避免覆盖原库）
- 凭据安全：密码通过 `PGPASSWORD` 环境变量传入子进程，不出现在命令行参数、日志或报告中
- 备份失败立即抛错并清理空文件，绝不生成空文件就宣称成功

#### Redis 共享限流

多实例部署时启用 Redis 共享限流计数，避免单机内存限流在扩容后失效：

```bash
TONGUE_REDIS_ENABLED=true
TONGUE_REDIS_URL=redis://:密码@主机:6379/0
```

优雅降级：未安装 redis 包或连接失败时自动回退进程内内存存储，不中断启动。`TONGUE_RATE_LIMIT_ENABLED=false` 可整体关闭限流。

#### 华为云 MaaS 大模型

默认使用本地 Ollama，切换到华为云 MaaS（OpenAI 兼容 Chat API）：

```bash
TONGUE_LLM_PROVIDER=maas
TONGUE_MAAS_BASE_URL=https://你的MaaS终端
TONGUE_MAAS_API_KEY=你的API密钥
TONGUE_MAAS_MODEL=模型名称
```

MaaS 不可用时上层自动回退 Ollama。仅依赖 `httpx`，不引入 OpenAI SDK。

#### 华为云 OBS 对象存储

默认使用本地文件存储，切换到 OBS：

```bash
TONGUE_STORAGE_BACKEND=obs
TONGUE_OBS_ACCESS_KEY=AK
TONGUE_OBS_SECRET_KEY=SK
TONGUE_OBS_ENDPOINT=obs.cn-north-4.myhuaweicloud.com
TONGUE_OBS_BUCKET=你的桶名
```

依赖：`pip install esdk-obs-python`。存储抽象层统一 `save/read/delete/exists/get_url` 接口，`get_url` 签发临时访问 URL 供前端直连 OBS。

#### 数据权限与角色

账户新增 `role`（默认 `user`）、`consent_at`、`consent_version` 字段。知识库写接口（上传/编辑）需 `admin` 或 `curator` 角色，删除需 `admin`，读接口对所有登录用户开放。可通过 `POST /api/v1/auth/consent` 记录用户数据处理同意。角色可在 `.env` 配置：

```bash
TONGUE_USER_ROLE_DEFAULT=user
# TONGUE_KB_ADMIN_ROLES / TONGUE_KB_CURATOR_ROLES 默认分别为 admin / admin,curator
```

### 4.0.3 知识库上传 TXT 文档

在桌面或手机页面进入「知识库」，点击添加按钮，默认打开「上传 TXT」模式。选择 `.txt` 文件，按需修改标题、分类和标签后保存；标题默认取文件名。上传成功后，正文会进入知识库，可通过搜索找到并继续编辑。

单个文件最大 5 MB，扩展名不区分大小写；支持 UTF-8（含 BOM）、GBK/GB18030，以及带 BOM 的 UTF-16/UTF-32。空文件、空白正文、损坏编码或二进制内容会提示错误。仍可切换「文字输入」手动添加，已有文档继续使用文字编辑。

接口为 `POST /api/v1/knowledge/docs/upload`，需登录，使用 multipart 表单：`file` 必填，`title`、`category`、`tags` 可选。文献还可传 `source_type`、`source_url` 和 `citation` 保存出处；来源链接使用 HTTP(S)。原有 JSON 创建和编辑接口保持兼容。

项目包含八篇已核对来源的中文舌象文献摘要，文件和来源清单见 `knowledge/literature/`。在已启动的新版本服务上，可通过真实 TXT 上传接口批量导入（相同 PMID/DOI 跳过）：

```powershell
$env:TONGUE_IMPORT_PASSWORD = '你的登录密码'
python scripts/import_tongue_literature.py --api-origin http://127.0.0.1:8000 --username admin
```

AI 问答按问题关键词检索相关正文片段，保留引用、原文链接、资料范围和研究限制。研究类问题不需要先上传舌照，也不会自动套用个人体质建议；来源卡可查看摘录和出处。文献关键词关联不能作为个人诊断或疗效的证明。

### 4.1 前端页面

服务启动后，打开浏览器访问：

> **http://localhost:8000**

这就是前端演示页面，无需单独启动前端服务。页面功能：

1. 拖拽或点击上传舌照图片（JPG/PNG）
2. 点击「开始 AI 分析」
3. 等待数秒，查看分析结果

可选 Streamlit 界面使用 `streamlit run web/app_fusion.py` 启动；后端不在本机 8000 端口时，设置 `TONGUE_API_ORIGIN` 为实际后端地址。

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

调用 `POST /api/v1/tongue/analyze` 接口，表单包含 `file` 和当前账号的 `member_id`。默认返回图片 URL；`generate_gradcam=true` 才生成热力图，`include_images=true` 才额外返回 base64。这两个开关独立。响应示例：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "image_url": "/uploads/20260804/a1b2c3d4.jpg",
    "member_id": 1,
    "history_id": 12,
    "persistence_status": "saved",
    "persistence_message": "分析记录已保存，可在历史记录中查看。",
    "request_id": "a1b2c3d4",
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
    "segmented_image_url": "/uploads/segmented/20260804/a1b2c3d4.png",
    "detection_image_url": "/uploads/detection/20260804/a1b2c3d4.png"
  }
}
```

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `code` | int | 0=成功；错误使用对应 HTTP 状态，包含 413（文件过大）、422（无效图片）、429（限流/繁忙）、504（推理超时） |
| `message` | string | 状态描述 |
| `data.image_url` | string | 原图路径，使用所属账号的 Bearer token 或 `?token=` 访问 |
| `data.member_id` / `data.history_id` | int / int或null | 分析所属成员与历史记录；保存关闭或失败时历史 ID 为空 |
| `data.persistence_status` | string | `saved`=历史已保存，`failed`=分析完成但历史保存失败，`disabled`=本次不保存历史；不能仅凭 `code=0` 宣称已保存 |
| `data.persistence_message` | string | 面向用户的保存状态说明；未保存时保留本页或主动下载报告，避免直接重新分析造成重复记录 |
| `data.request_id` | string | 推理请求标识 |
| `data.color` | object | 舌色分类结果，含 `name`（分类名）和 `confidence`（置信度 0~1） |
| `data.coated` | object | 苔色分类结果 |
| `data.crack` | object | 裂纹分类结果 |
| `data.indent` | object | 齿痕分类结果 |
| `data.suggestion` | string | 中医辨证建议文本 |
| `data.warnings` | array | 警告信息列表（如置信度过低时提示人工复核） |
| `data.rejected` | bool | 本次结果是否不足以可靠解读；图片格式、质量或舌体检查失败也可能直接返回4xx，不产生成功结果 |
| `data.segmented_image_url` | string | 分割裁剪图，鉴权方式同原图 |
| `data.detection_image_url` | string | 检测可视化图，检测可用时返回 |
| `data.gradcam_image_url` | string | 热力图，明确请求生成且未拒诊时返回 |
| `data.segmented_image` 等 | string | 仅 `include_images=true` 时额外返回 base64 图 |

拒诊结果不生成确定体质及其饮食/作息推断；前端对旧历史中的拒诊报告也按状态隐藏这些结论。原始模型输出不因显示状态而改写为人工确认标签。

### 四个分类维度的可选值

| 维度 | 可选结果 |
|------|---------|
| 舌色 (color) | 淡红舌、淡白舌、深红舌 |
| 苔色 (coated) | 无苔、白苔、黄苔 |
| 裂纹 (crack) | 无裂纹、裂纹舌 |
| 齿痕 (indent) | 无齿痕、齿痕舌 |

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
| `/login` | GET | 登录页面 |
| `/api/v1/health` | GET | 存活检查，恒 200（公开） |
| `/api/v1/ready` | GET | 就绪检查，返回 200/503（公开） |
| `/api/v1/auth/login` | POST | 登录获取 token（公开，限速 5 次/分钟） |
| `/api/v1/auth/me` | GET | 当前登录账号信息 |
| `/api/v1/tongue/upload` | POST | 仅上传图片，返回图片 URL（需登录） |
| `/api/v1/tongue/analyze` | POST | 上传 + 推理 + 返回诊断结果（需登录，限速 10 次/分钟） |
| `/api/v1/history/stats` | GET | 当前账号或指定成员的完整历史统计，不受历史列表分页上限影响 |
| `/uploads/{path}` | GET | 访问已上传的图片（需登录，支持 `?token=`） |
| `/docs` | GET | Swagger API 文档 |

> 除标注「公开」的接口外，其余接口均需请求头 `Authorization: Bearer <token>`。

`GET /api/v1/history/stats` 可传 `?member_id=成员ID`，统计当前账号有权访问的该成员（包括已归档成员）；不传时 `scope=account`、`member_id=null`，汇总本账号全部成员及已归档成员，`includes_archived_members=true`。指定成员时 `scope=member`，不汇入其他成员记录。

响应的 `data` 包含 `total_records`（全部已保存记录）、`usable_records`（未拒诊）、`rejected_records`（拒诊）和 `latest_record`（最新一次已保存记录，无记录时为 `null`）。最新记录即使拒诊也会保留，并清空其体质推断，避免显示成上一次有效结论；统计失败时前端显示失败与重试提示，不把错误当成零条记录。

历史详情可选择“围绕本次报告咨询”。客户端仅传成员与报告编号，服务端重新校验归属并读取原记录；聊天页显示所选成员、报告时间及是否信息不足，收到 `context_updated.data` 确认后才允许提问。同成员换报告、换成员或切回最近可用报告会清空当前对话；默认最近可用模式优先在近期记录中读取未拒诊报告，均拒诊时使用最近一次并提示信息不足。报告已删除、成员已归档或绑定解析失败时，WebSocket 错误标记 `context_invalid=true`，两端取消绑定并阻止沿用旧报告，重新合法选择后恢复。

`GET /api/v1/members?include_inactive=true` 返回当前账号的在用及归档成员，默认不传仍只返回在用成员。历史页提供独立的归档只读区，可按归档成员查阅原记录，不改变当前分析成员，也不提供咨询、分析或删除入口。归档区展示完整记录总数，列表最多展示最近 500 条；列表失败和零记录分别显示。

桌面、手机和独立历史页的普通列表分别显示加载、空记录和失败状态，并提供重试。同一成员刷新失败时保留上次已加载内容；切换成员后不保留上一成员的记录，权限变化时清除不可访问内容。列表最多展示最近 50 条。

数据处理同意支持一次性继续原分析请求：只有成员、照片和请求仍一致时，“同意并继续”才续交一次；换图、换成员或取消后不再自动提交，需重新发起。同意记录失败可重试；从页面初始同意弹窗进入、没有待提交请求时，仅记录同意。

手机页允许缩放，滑动切页避开输入、相机、弹窗、图片和横向滚动区域；浏览器返回/前进恢复页签及滚动位置，导航记录不保存或改写成员和报告绑定。拍照引导页复用 `/mobile` 的现有拍照/相册入口，跳转后由用户点击相应按钮，不自动请求设备权限。物理手机待验步骤见 [手机验收清单](outputs/stages12_20261030/PHONE_CHECKLIST.md)；浏览器视口模拟不能替代真机操作。

---

## 七、CPU 模式

默认 `device=auto`，有 GPU 用 GPU，没有则自动降级为 CPU。

如需强制使用 CPU（演示环境无 GPU 时），在启动命令前加环境变量：

```cmd
set TONGUE_DEVICE=cpu
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

或在项目根目录创建 `.env` 文件：

```
TONGUE_DEVICE=cpu
```

实际时延受设备、图片尺寸和热力图开关影响，可用 `scripts/bench_inference.py` 在部署设备上重复测量 P50/P95。

---

## 八、常见问题

### Q1: 启动报错 `ModuleNotFoundError: No module named 'fastapi'`

依赖未安装或装到了错误的环境。确保使用正确的 Python 路径：

```cmd
python -m pip install -r requirements.txt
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
python -m uvicorn api.main:app --host 0.0.0.0 --port 8080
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
├── local_data/                  # 数据库、图片、备份、密钥（自动创建）
├── data/                        # 训练数据集（演示时不需要）
├── requirements.txt             # Python 依赖列表
├── start.bat                    # 一键启动脚本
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
│  舌体检测校验   │  掩码面积占比默认 1.5%～80%
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  裁剪 + 缩放    │  默认 224×224 输入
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
│  Grad-CAM 热力图 │  按需生成可解释性可视化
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

## 十二、回归与性能验证

在项目根目录、已经激活的 Python 环境中执行：

```bash
python -m pytest api/tests/ -q
node scripts/test_frontend_state.cjs --streamlit
node scripts/test_knowledge_upload.cjs
node scripts/test_interaction_states.cjs
node scripts/test_statistics_ui.cjs
node scripts/test_mobile_analysis.cjs
node scripts/test_camera_capture.cjs
node scripts/test_report_chat.cjs
node scripts/test_archive_history.cjs
node scripts/test_history_consent.cjs
node scripts/test_mobile_navigation.cjs
python scripts/bench_inference.py --repeats 5 --no-gradcam --output outputs/bench_default.json
python scripts/bench_inference.py --repeats 5 --gradcam --output outputs/bench_gradcam.json
python scripts/bench_inference.py --compare outputs/bench_gradcam.json --output outputs/bench_default.json
```

后端回归使用临时数据库和合成模型，覆盖账号隔离、归档、WAL 备份、聊天上下文、检测契约及 CPU 训练。前端回归无需 npm 包，用隔离 DOM/fetch 执行页面原始函数，覆盖成员切换、过期响应、表单绑定与 HTML 转义。真实权重基准需要训练数据中的图片，或通过 `--image 路径` 指定图片；它校验分类、置信度、拒诊和检测框数一致性，记录 P50/P95 和 CUDA 峰值显存。

训练和评估使用同源图分组，验证集独立关闭随机增强。`--seed` 控制训练随机性，`--val-seed` 控制验证划分，评估时应保持训练所用的验证划分。三随机种子实验使用独立权重名，先生成计划：

```bash
python scripts/run_multiseed_comparison.py --name corrected_v1 --epochs 80 --seeds 7 42 2024 --val-seed 42
```

添加 `--run` 执行三轮训练与评估，添加 `--aggregate` 汇总已完成报告的均值、标准差、逐类指标及混淆矩阵。新实验保存在 `weights/multitask/*corrected_v1*` 和 `outputs/multiseed/corrected_v1/`；部署权重需依据验证结果另行选择。历史权重缺少完整训练划分元数据时，重新评估仅供诊断，不能作为全新独立测试集的泛化证明。
