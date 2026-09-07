# Cloudflare Tunnel 外网访问配置指南

> **目标**：将本地 `http://localhost:8000` 的舌诊服务暴露到外网，通过自定义域名访问，自带 HTTPS，无需公网 IP。

---

## 前提条件

1. 注册一个 [Cloudflare 账号](https://dash.cloudflare.com/sign-up)（免费）
2. 拥有一个域名，并将 DNS 托管到 Cloudflare（在 Cloudflare 添加你的域名，按提示修改注册商的 NS 记录）
3. 如果没有域名，可以在 Cloudflare 注册 `.com` / `.cn` 等域名（约 $10/年），或使用免费的子域名服务

---

## 方式一：快速临时访问（Quick Tunnel，无需域名）

适合临时演示，30 秒搞定，但每次重启 URL 会变。

### 第 1 步：下载 cloudflared

打开 [Cloudflare 官方下载页](https://github.com/cloudflare/cloudflared/releases/latest)，下载 `cloudflared-windows-amd64.exe`。

放到项目目录下，重命名为 `cloudflared.exe`：

```
Tongue_diagnosis\
├── cloudflared.exe        ← 放这里
├── api\
├── web\
└── 启动舌诊系统.bat
```

### 第 2 步：启动服务后，另开一个 CMD 窗口运行

```cmd
cd C:\Users\31553\Desktop\Tongue_diagnosis-main\Tongue_diagnosis
cloudflared.exe tunnel --url http://localhost:8000
```

### 第 3 步：获取外网链接

终端会输出类似：

```
Your quick Tunnel has been created! Visit it at:
  https://random-words-1234.trycloudflare.com
```

打开这个链接，外网就能访问你的舌诊系统了。

> **注意**：临时链接每次重启都会变，关掉 CMD 窗口就失效。

---

## 方式二：固定域名访问（Named Tunnel，推荐长期使用）

适合长期使用，域名固定，支持自定义子域名。

### 第 1 步：下载 cloudflared

同方式一，将 `cloudflared.exe` 放到项目目录。

### 第 2 步：登录认证

```cmd
cd C:\Users\31553\Desktop\Tongue_diagnosis-main\Tongue_diagnosis
cloudflared.exe tunnel login
```

浏览器会自动打开，选择你在 Cloudflare 上的域名，点击授权。授权成功后，本地会生成凭证文件：

```
C:\Users\31553\.cloudflared\cert.pem
```

### 第 3 步：创建隧道

```cmd
cloudflared.exe tunnel create tongue-diagnosis
```

输出类似：

```
Created tunnel tongue-diagnosis with id xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

记下这个 Tunnel ID，同时会生成凭证文件：

```
C:\Users\31553\.cloudflared\<tunnel-id>.json
```

### 第 4 步：配置 DNS 记录

将你的域名子域指向这个隧道（Cloudflare 会自动创建 CNAME）：

```cmd
cloudflared.exe tunnel route dns tongue-diagnosis tongue.yourdomain.com
```

> 把 `yourdomain.com` 替换为你自己的域名。
> 执行后 Cloudflare 会自动添加一条 CNAME 记录。

### 第 5 步：创建配置文件

在 `C:\Users\31553\.cloudflared\` 目录下创建 `config.yml`：

```yaml
tunnel: <你的 Tunnel ID>
credentials-file: C:\Users\31553\.cloudflared\<你的 Tunnel ID>.json

ingress:
  # 舌诊服务
  - hostname: tongue.yourdomain.com
    service: http://localhost:8000
  # 兜底规则（必须有）
  - service: http_status:404
```

> 将 `<你的 Tunnel ID>` 替换为第 3 步获取的 ID，`tongue.yourdomain.com` 替换为你的域名。

### 第 6 步：启动隧道

```cmd
cloudflared.exe tunnel run tongue-diagnosis
```

现在访问 `https://tongue.yourdomain.com` 即可。

---

## 方式三：一键启动脚本（服务 + 隧道一起跑）

将以下内容保存为 `启动舌诊系统_外网.bat`，放在项目目录下：

```bat
@echo off
chcp 65001 >nul 2>nul
title Tongue Diagnosis System

set "PROJECT_DIR=%~dp0"
set "PYTHON_EXE=D:\ProgramData\anaconda3\envs\p3139\python.exe"
set "PIP_EXE=D:\ProgramData\anaconda3\envs\p3139\Scripts\pip.exe"

set "PYTHONPATH="
set "PYTHONHOME="

cd /d "%PROJECT_DIR%"

echo ============================================
echo   Tongue Diagnosis System
echo ============================================
echo.

REM --- Check frontend ---
if not exist "web\dist\index.html" (
    echo [1/3] Building frontend...
    cd web
    call npm install
    call npm run build
    cd ..
    echo       Frontend built!
    echo.
) else (
    echo [1/3] Frontend already built, skip
)

REM --- Check Python deps ---
echo [2/3] Checking Python dependencies...
"%PYTHON_EXE%" -c "import fastapi, uvicorn, pydantic_settings" 2>nul
if errorlevel 1 (
    echo       Installing dependencies to p3139...
    "%PIP_EXE%" install fastapi "uvicorn[standard]" python-multipart pydantic-settings
    echo       Dependencies installed!
) else (
    echo       Dependencies ready
)
echo.

REM --- Start backend ---
echo [3/3] Starting backend + Cloudflare Tunnel...
echo.
echo   Local:  http://localhost:8000
echo   API:    http://localhost:8000/docs
echo.
echo   Press Ctrl+C to stop
echo ============================================
echo.

start "Cloudflare Tunnel" cmd /c "cloudflared.exe tunnel run tongue-diagnosis"

"%PYTHON_EXE%" -m uvicorn api.main:app --host 0.0.0.0 --port 8000

taskkill /fi "WindowTitle eq Cloudflare Tunnel*" /f >nul 2>nul
pause
```

双击即可同时启动后端服务和 Cloudflare 隧道，关掉窗口时隧道也会一起关闭。

---

## 设置为 Windows 系统服务（开机自启）

如果希望开机自动运行隧道（无需手动开 CMD）：

```cmd
cloudflared.exe service install
```

这会将 cloudflared 注册为 Windows 服务，读取 `C:\Users\31553\.cloudflared\config.yml` 配置自动启动。

管理服务：

```cmd
REM 查看状态
sc query cloudflared

REM 启动
sc start cloudflared

REM 停止
sc stop cloudflared

REM 卸载
cloudflared.exe service uninstall
```

---

## 常见问题

### Q: WebSocket 能正常工作吗？

可以。Cloudflare Tunnel 默认支持 WebSocket，舌诊系统的 `/ws/diagnose` 渐进式诊断功能不受影响。

### Q: 访问速度慢怎么办？

Cloudflare 在全球有节点，中国大陆访问可能偶尔较慢。可以：
- 在 Cloudflare Dashboard → Network → 开启 **Argo Smart Routing**（付费）
- 或考虑使用国内的内网穿透工具（如 frp + 国内云服务器）

### Q: 免费额度有限制吗？

Cloudflare Tunnel 本身免费，不限制流量。但 Cloudflare 的免费计划：
- 不支持上传大文件（限制 100MB，舌诊图片通常 < 10MB，不影响）
- 不支持某些高级安全策略

### Q: 如何查看隧道状态？

```cmd
cloudflared.exe tunnel info tongue-diagnosis
```

或在 Cloudflare Dashboard → Zero Trust → Networks → Tunnels 查看在线状态和连接日志。

---

## 方案对比总结

| 特性 | Quick Tunnel | Named Tunnel |
|------|-------------|--------------|
| 需要域名 | 否 | 是 |
| URL 固定 | 否，每次变化 | 是 |
| HTTPS | 自动 | 自动 |
| WebSocket | 支持 | 支持 |
| 适合场景 | 临时演示 | 长期使用 |
| 配置复杂度 | 极低 | 中等（一次性配置） |
| 开机自启 | 不支持 | 支持 |

**建议**：先用 Quick Tunnel 验证能跑通，再配置 Named Tunnel 做长期使用。
