@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
title 舌望家康 Tongue Diagnosis System
cd /d "%~dp0"

rem 使用 UTF-8 输出，避免 Python 日志与终端的中文编码不一致。
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONHOME="
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PY="
for /f "delims=" %%p in ('powershell -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\select_python.ps1"') do set "PY=%%p"
if not defined PY set "PY=python"

set "PORT=8000"
if defined TONGUE_PORT set "PORT=%TONGUE_PORT%"
set "LOGDIR=%~dp0logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
set "APLOG=%LOGDIR%\api_server.log"
set "FOLLOW_API="

echo ========================================
echo   舌望家康 - AI 中医舌象诊断 一键启动
echo ========================================
echo.

echo [1/6] 检查模型权重...
if not exist "weights\segmentation\best_unet.pth" (
    echo   [警告] 未找到分割权重 weights\segmentation\best_unet.pth
)
if not exist "weights\multitask\best_multitask.pth" (
    echo   [警告] 未找到分类权重 weights\multitask\best_multitask.pth
)
if not exist "weights\detection\best_detect.pt" (
    echo   [提示] 未找到检测权重，YOLO 检测将以降级模式运行
)

echo [2/6] 检查端口 %PORT% 是否占用...
netstat -ano | findstr /C:":%PORT% " | findstr /I "LISTENING" >nul 2>&1
if not errorlevel 1 (
    powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/api/v1/ready' -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
    if not errorlevel 1 goto :existing
    echo   [错误] 端口 %PORT% 已被占用，但项目服务尚未就绪
    goto :fail
)

echo [3/6] 检查 Python 依赖...
"%PY%" -c "import fastapi, uvicorn, torch, PIL, httpx" >nul 2>&1
if errorlevel 1 (
    echo   [提示] 缺少依赖，正在安装，请耐心等待...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto :fail
)

call :check_ollama

echo [5/6] 启动 API 服务 http://localhost:%PORT% ...
echo   实时日志将显示在 TongueAPI 窗口，同时保存到 %APLOG%
if not exist "start_api.bat" (
    echo   [错误] 缺少 start_api.bat，无法启动服务
    goto :fail
)
start "TongueAPI" "%ComSpec%" /d /c ""%~dp0start_api.bat""

echo [6/6] 等待服务就绪，首次加载模型可能需要一些时间...
set "WAITCOUNT=0"

:waitloop
set /a WAITCOUNT+=1 >nul
if %WAITCOUNT% gtr 90 (
    echo   [错误] 服务长时间未就绪，请查看 TongueAPI 窗口的错误信息
    goto :fail
)
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:%PORT%/api/v1/ready' -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { exit 1 }"
if not errorlevel 1 goto :ready
timeout /t 2 /nobreak >nul
goto :waitloop

:check_ollama
echo [4/6] 检查 Ollama（可选）...
where ollama >nul 2>&1
if errorlevel 1 (
    echo   未检测到 Ollama，AI 助手将使用内置中医知识回答
    echo   如需本地模型对话，可稍后运行 ollama_setup.bat
    exit /b 0
)
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:11434/api/tags' -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
    echo   正在启动 Ollama...
    if not defined OLLAMA_HOST set "OLLAMA_HOST=127.0.0.1:11434"
    start "Ollama" /min ollama serve
    timeout /t 2 /nobreak >nul
) else (
    echo   Ollama 服务已运行
)
exit /b 0

:ready
echo   服务已就绪，正在打开浏览器...
goto :open

:existing
set "FOLLOW_API=1"
echo   服务已经运行，将在此窗口显示已有服务日志。

:open
start "" "http://localhost:%PORT%"
echo.
echo ========================================
echo   启动完成！
echo   桌面端工作台: http://localhost:%PORT%
echo   移动端应用:   http://localhost:%PORT%/mobile
echo   拍照引导页:   http://localhost:%PORT%/capture-guide
echo   API 文档:     http://localhost:%PORT%/docs
echo   服务日志:     %APLOG%
echo ========================================
echo.
if defined FOLLOW_API goto :follow_existing
echo   请保留 TongueAPI 窗口，图片接收、推理和分析耗时会实时显示。
echo   此启动窗口可以关闭；停止服务请在 TongueAPI 窗口按 Ctrl+C。
pause
exit /b 0

:follow_existing
echo   正在持续查看已有服务日志，按 Ctrl+C 停止查看。
"%PY%" -u "%~dp0scripts\run_api.py" --follow
pause
exit /b 0

:fail
echo.
echo ========================================
echo   启动失败，请查看 TongueAPI 窗口或以下日志末尾：
echo   %APLOG%
echo ----------------------------------------
powershell -NoProfile -Command "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); Get-Content -LiteralPath $env:APLOG -Encoding UTF8 -Tail 25 -ErrorAction SilentlyContinue"
echo ----------------------------------------
echo   请检查端口占用、Python 依赖和模型权重路径。
echo ========================================
echo.
pause
exit /b 1
