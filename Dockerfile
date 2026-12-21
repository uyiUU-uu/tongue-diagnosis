# 舌望家康 — All-in-One 镜像（CPU 推理）
# 构建:  docker build -t tongue-app .
# 运行:  docker run -d -p 8000:8000 -v tongue_data:/app/local_data \
#          -e TONGUE_BOOTSTRAP_PASSWORD=你的密码 tongue-app
# 局域网手机访问: http://<宿主机IP>:8000

ARG PYTHON_IMAGE=python:3.13-slim
FROM ${PYTHON_IMAGE}

WORKDIR /app

# 安装 PostgreSQL 16 客户端工具（pg_dump/psql），版本与服务端 PG16 匹配
# python:3.13-slim 基于 Debian Bookworm，需先装 curl+ca-certificates 再添加 PG 官方 APT 源
# 固定 PG16 客户端避免 PG17 生成 PG16 不认识的 SET transaction_timeout 等参数
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates gnupg lsb-release \
    && echo "deb https://apt.postgresql.org/pub/repos/apt $(lsb_release -cs)-pgdg main" \
       > /etc/apt/sources.list.d/pgdg.list \
    && curl -fsSL https://apt.postgresql.org/pub/repos/apt/ACCC4CF8.asc \
       | gpg --dearmor -o /etc/apt/trusted.gpg.d/pgdg.gpg \
    && apt-get update \
    && apt-get install -y --no-install-recommends postgresql-client-16 \
    && apt-get purge -y gnupg lsb-release \
    && apt-get autoremove -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# 先装依赖（利用镜像层缓存）；CPU torch + 官方 headless YOLO/OpenCV，免装显示库
COPY requirements-lock.txt ./
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 \
        --index-url https://download.pytorch.org/whl/cpu \
    && grep -viE "^(torch|torchvision)==" requirements-lock.txt \
       | sed -e 's/^opencv-python==/opencv-python-headless==/' \
             -e 's/^ultralytics==/ultralytics-opencv-headless==/' > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt

# psycopg_pool 未在 requirements-lock.txt 中锁定，补充安装（PostgreSQL 连接池必需）
RUN pip install --no-cache-dir "psycopg_pool>=3.2,<4"

# 代码与模型权重（weights/ 必须随镜像分发，CI 之外推理必需）
COPY api/ ./api/
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY knowledge/ ./knowledge/
COPY web/ ./web/
COPY weights/ ./weights/
COPY configs/ ./configs/

ENV TONGUE_DATA_ROOT=/app/local_data \
    TONGUE_DEVICE=cpu \
    TONGUE_HOST=0.0.0.0 \
    TONGUE_PORT=8000

# 数据卷：SQLite + 图片 + 备份 + JWT 密钥，挂卷后容器升级不丢数据
VOLUME ["/app/local_data"]

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready',timeout=3)" || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
