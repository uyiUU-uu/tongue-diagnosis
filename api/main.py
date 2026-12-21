# -*- coding: utf-8 -*-
"""
舌望家康 — FastAPI 应用入口 (最小可用版)

启动方式:
    cd Tongue_diagnosis
    uvicorn api.main:app --host 0.0.0.0 --port 8000

接口:
    GET  /api/v1/health           健康检查
    POST /api/v1/tongue/upload     上传舌照
    POST /api/v1/tongue/analyze    上传+推理+返回结果
    GET  /uploads/...              访问已上传的图片
    GET  /docs                     API 文档
"""
import sys
import os
import asyncio
import time
import uuid

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from contextlib import asynccontextmanager
from pathlib import Path
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from slowapi.errors import RateLimitExceeded

from api.config import settings
from api.logging_config import setup_logging
from api.rate_limit import limiter

# 统一日志：控制台 + 文件（D:/本地数据库/logs/app.log），幂等可重复 import
setup_logging()
logger = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期"""
    logger.info(f"[App] 启动中... device={settings.effective_device}")

    # 确保 uploads 目录存在
    uploads_dir = settings.project_root / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"[App] uploads 目录: {uploads_dir}")

    # 预加载模型
    try:
        from api.services.model_manager import ModelManager
        ModelManager()
        logger.info("[App] 模型加载成功")
    except Exception as e:
        logger.warning(f"[App] 模型加载失败 (首次请求时会重试): {e}")

    # 首次启动创建初始管理员账号（存量家庭成员数据自动归属该账号）
    try:
        from api.services import auth
        auth.ensure_bootstrap_account()
    except Exception as e:
        logger.error(f"[App] 初始化账号失败: {e}")

    # 旧版数据目录检测：旧目录有数据但新库为空 → 提醒迁移
    _warn_legacy_data_dir()

    # 每日自动备份 SQLite（仅数据库、保留 7 份；图片全量备份走管理接口手动触发）
    backup_task = cleanup_task = None
    try:
        from api.services import database
        path = database.backup_db_only()
        logger.info(f"[备份] 数据库已备份: {path}")
        backup_task = asyncio.create_task(_daily_backup_loop())
        cleanup_task = asyncio.create_task(_hourly_cleanup_loop())
    except Exception as e:
        logger.warning(f"[备份] 自动备份启动失败: {e}")

    logger.info(f"[App] 启动完成 → http://localhost:{settings.port}/docs")
    yield

    if backup_task:
        backup_task.cancel()
    if cleanup_task:
        cleanup_task.cancel()
    logger.info("[App] 已停止")


# 旧版默认数据目录（v1.x 写死路径），仅用于迁移检测
LEGACY_DATA_ROOT = Path("D:/本地数据库")


def _warn_legacy_data_dir() -> None:
    """检测到旧数据目录且新库为空时，打印迁移指引"""
    try:
        if (LEGACY_DATA_ROOT.is_dir()
                and settings.data_root != LEGACY_DATA_ROOT
                and not settings.db_path.exists()):
            logger.warning("=" * 60)
            logger.warning(f"[迁移提醒] 检测到旧数据目录: {LEGACY_DATA_ROOT}")
            logger.warning(f"[迁移提醒] 当前数据目录:    {settings.data_root}（数据库为空）")
            logger.warning("[迁移提醒] 如需迁移历史数据，请停止服务后运行:")
            logger.warning("[迁移提醒]   python scripts/migrate_data.py")
            logger.warning("[迁移提醒] 或配置 TONGUE_DATA_ROOT=D:/本地数据库 继续使用旧目录")
            logger.warning("=" * 60)
    except Exception:
        pass


async def _daily_backup_loop() -> None:
    """每日备份 SQLite 数据库（保留最近 7 份）"""
    while True:
        await asyncio.sleep(24 * 3600)
        try:
            from api.services import database
            path = database.backup_db_only()
            logger.info(f"[备份] 数据库已备份: {path}")
        except Exception as e:
            logger.warning(f"[备份] 失败: {e}")


async def _hourly_cleanup_loop() -> None:
    """每小时清理超过 temp_image_ttl 且未被记录引用的临时图片（启动时先跑一次）"""
    while True:
        try:
            from api.services import database
            database.cleanup_temp_images()
        except Exception as e:
            logger.warning(f"[清理] 过期图片清理失败: {e}")
        await asyncio.sleep(3600)


app = FastAPI(
    title="舌望家康 — AI 中医舌象诊断",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS（显式收敛方法与请求头，不再全开）
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Admin-Token"],
)

# 限流器（slowapi）
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request: Request, exc: RateLimitExceeded):
    return JSONResponse(
        status_code=429,
        content={"code": 429, "message": "请求过于频繁，请稍后再试", "data": None},
    )


# 安全响应头（CSP 对单文件 HTML 保持兼容：允许内联脚本/样式，但禁止外部源）
@app.middleware("http")
async def security_headers(request: Request, call_next):
    measured = request.method == "POST" and request.url.path == "/api/v1/tongue/analyze"
    if measured:
        started = time.perf_counter()
        request.state.analysis_request_id = uuid.uuid4().hex
        request.state.analysis_timings = {}
    status = 500
    try:
        resp = await call_next(request)
        status = resp.status_code
    finally:
        if measured:
            elapsed_ms = (time.perf_counter() - started) * 1000
            stages = request.state.analysis_timings
            # Only server-generated identifiers and fixed numeric timing fields.
            names = ("pipeline", "validate", "upload_store", "queue", "inference", "report", "result_store", "persist")
            values = [(name, stages[name]) for name in names if name in stages]
            timing = ", ".join([f"app;dur={elapsed_ms:.3f}"] +
                               [f"{name};dur={duration:.3f}" for name, duration in values])
            logger.info("[AnalyzeTiming] id=%s status=%d %s",
                        request.state.analysis_request_id, status, timing)
    if measured:
        resp.headers["Server-Timing"] = timing
        resp.headers["X-Analysis-Request-ID"] = request.state.analysis_request_id
    # 鉴权图片和账号数据不能被浏览器或公网 CDN 缓存；也覆盖 401/404/422 响应。
    if request.url.path.startswith(("/api/", "/uploads/")):
        resp.headers["Cache-Control"] = "private, no-store"
        resp.headers["Pragma"] = "no-cache"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "same-origin"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; "
        "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "connect-src 'self' ws: wss:"
    )
    return resp


# uploads 目录仍确保存在（写入用），但不再公开静态挂载 —— 改由 api/routers/uploads.py 鉴权访问
uploads_dir = settings.image_dir / "original"
uploads_dir.mkdir(parents=True, exist_ok=True)

# 挂载前端演示页面
from fastapi.responses import FileResponse

desktop_html = settings.project_root / "web" / "desktop.html"
if desktop_html.exists():
    @app.get("/", include_in_schema=False)
    async def serve_desktop():
        return FileResponse(str(desktop_html))
    logger.info(f"[App] 桌面端页面: http://localhost:{settings.port}/")

app_html = settings.project_root / "web" / "app.html"
if app_html.exists():
    @app.get("/mobile", include_in_schema=False)
    async def serve_app():
        return FileResponse(str(app_html))
    logger.info(f"[App] 移动端页面: http://localhost:{settings.port}/mobile")

capture_guide_html = settings.project_root / "web" / "capture-guide.html"
if capture_guide_html.exists():
    @app.get("/capture-guide", include_in_schema=False)
    async def serve_capture_guide():
        return FileResponse(str(capture_guide_html))
    logger.info(f"[App] 拍照引导页面: http://localhost:{settings.port}/capture-guide")

demo_html = settings.project_root / "web" / "demo.html"
if demo_html.exists():
    @app.get("/demo", include_in_schema=False)
    async def serve_demo():
        return FileResponse(str(demo_html))
    logger.info(f"[App] 旧版演示页面: http://localhost:{settings.port}/demo")

# 前端静态资源（app.html 抽出的 CSS/JS；公开资产，非用户数据）
from fastapi.staticfiles import StaticFiles as _StaticFiles
_static_dir = settings.project_root / "web" / "static"
if _static_dir.is_dir():
    app.mount("/static", _StaticFiles(directory=str(_static_dir)), name="static")

# 注册路由
from api.routers import (
    tongue_router, profile_router, chat_router, knowledge_router, anomaly_router,
    auth_router, uploads_router, report_router,
)
app.include_router(auth_router)
app.include_router(tongue_router)
app.include_router(profile_router)
app.include_router(chat_router)
app.include_router(knowledge_router)
app.include_router(anomaly_router)
app.include_router(uploads_router)
app.include_router(report_router)

# 登录页与前端鉴权脚本（无需鉴权）
login_html = settings.project_root / "web" / "login.html"
if login_html.exists():
    @app.get("/login", include_in_schema=False)
    async def serve_login():
        return FileResponse(str(login_html))

auth_js = settings.project_root / "web" / "auth.js"
if auth_js.exists():
    @app.get("/auth.js", include_in_schema=False)
    async def serve_auth_js():
        return FileResponse(str(auth_js), media_type="application/javascript")

# 挂载个人档案页面
profile_html = settings.project_root / "web" / "profile.html"
if profile_html.exists():
    @app.get("/profile", include_in_schema=False)
    async def serve_profile():
        return FileResponse(str(profile_html))
    logger.info(f"[App] 个人档案页面: http://localhost:{settings.port}/profile")

# 挂载历史记录页面
history_html = settings.project_root / "web" / "history.html"
if history_html.exists():
    @app.get("/history", include_in_schema=False)
    async def serve_history():
        return FileResponse(str(history_html))
    logger.info(f"[App] 历史记录页面: http://localhost:{settings.port}/history")

# 挂载家庭管理页面
family_html = settings.project_root / "web" / "family.html"
if family_html.exists():
    @app.get("/family", include_in_schema=False)
    async def serve_family():
        return FileResponse(str(family_html))
    logger.info(f"[App] 家庭管理页面: http://localhost:{settings.port}/family")

# 挂载 A4 舌象报告页（可编辑 + 审签）
report_html = settings.project_root / "web" / "report.html"
if report_html.exists():
    @app.get("/report", include_in_schema=False)
    async def serve_report():
        return FileResponse(str(report_html))
    logger.info(f"[App] 舌象报告页面: http://localhost:{settings.port}/report")


# 全局异常处理
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"code": 422, "message": "参数校验失败", "data": str(exc.errors())},
    )


@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    # 完整异常只写日志，对外不泄露内部细节（路径/SQL/依赖版本等）
    logger.error(f"未捕获异常: {request.method} {request.url.path} {type(exc).__name__}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": "服务器内部错误，请稍后重试", "data": None},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=settings.host, port=settings.port, reload=False)
