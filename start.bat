@echo off
chcp 936 >nul
title 舌望家康 Tongue Diagnosis System
cd /d "%~dp0"

rem 使用项目的 conda 环境解释器（已安装全部依赖），避免 PATH 里其它 Python 干扰
set "PY=D:\ProgramData\anaconda3\envs\p3139\python.exe"
if not exist "%PY%" set "PY=python"

echo ========================================
echo   舌望家康 — AI 中医舌象诊断 一键启动
echo ========================================
echo.

echo [1/5] 检查模型权重...
if not exist "weights\segmentation\best_unet.pth" (
    echo   [警告] 未找到分割权重 weights\segmentation\best_unet.pth
)
if not exist "weights\multitask\best_multitask.pth" (
    echo   [警告] 未找到多任务权重 weights\multitask\best_multitask.pth
)
if not exist "weights\detection\best_detect.pt" (
    echo   [提示] 未找到检测权重，YOLO 检测将以降级模式运行
)

echo [2/5] 检查 Python 依赖...
"%PY%" -c "import fastapi, uvicorn, torch, PIL, httpx" >nul 2>&1
if %errorlevel% neq 0 (
    echo   [提示] 缺少依赖，正在自动安装（约需数分钟）...
    "%PY%" -m pip install -r requirements.txt -q
)

echo [3/5] 检查 Ollama...
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo   [提示] 未检测到 Ollama，AI 助手将使用内置中医规则引擎
    echo   （如需大模型对话，请先运行 ollama_setup.bat）
) else (
    curl -s --max-time 2 http://127.0.0.1:11434/api/tags >nul 2>&1
    if %errorlevel% neq 0 (
        set OLLAMA_MODELS=D:\Apps\ollama\models
        set OLLAMA_HOST=0.0.0.0:11434
        start "Ollama" ollama serve
        timeout /t 2 /nobreak >nul
    ) else (
        echo   Ollama 服务已在运行
    )
)

echo [4/5] 启动 API 服务 (http://localhost:8000)...
set PYTHONPATH=%~dp0
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONDONTWRITEBYTECODE=1
start "TongueAPI" "%PY%" -m uvicorn api.main:app --host 0.0.0.0 --port 8000

echo [5/5] 等待服务就绪并打开浏览器...
timeout /t 6 /nobreak >nul
start http://localhost:8000

echo.
echo ========================================
echo   启动完成！
echo   桌面端工作台: http://localhost:8000
echo   移动端应用:   http://localhost:8000/mobile
echo   拍照引导页:   http://localhost:8000/capture-guide
echo   API 文档:     http://localhost:8000/docs
echo ========================================
echo.
pause
