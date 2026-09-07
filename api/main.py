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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from contextlib import asynccontextmanager
from pathlib import Path
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError

from api.config import settings
from api.logging_config import setup_logging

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

    logger.info(f"[App] 启动完成 → http://localhost:{settings.port}/docs")
    yield
    logger.info("[App] 已停止")


app = FastAPI(
    title="舌望家康 — AI 中医舌象诊断",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载 uploads 静态目录 (指向本地数据库 original 目录，必须先创建再挂载)
uploads_dir = settings.image_dir / "original"
uploads_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=str(uploads_dir)), name="uploads")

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

# 注册路由
from api.routers import tongue_router, profile_router, chat_router, knowledge_router, anomaly_router
app.include_router(tongue_router)
app.include_router(profile_router)
app.include_router(chat_router)
app.include_router(knowledge_router)
app.include_router(anomaly_router)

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


# 全局异常处理
@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"code": 422, "message": "参数校验失败", "data": str(exc.errors())},
    )


@app.exception_handler(Exception)
async def global_handler(request: Request, exc: Exception):
    logger.error(f"未捕获异常: {type(exc).__name__}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"code": 500, "message": f"服务器错误: {str(exc)}", "data": None},
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host=settings.host, port=settings.port, reload=False)
