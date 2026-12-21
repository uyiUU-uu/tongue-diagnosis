#!/bin/bash
# Docker Compose 部署验证脚本
# 用法: bash scripts/verify_deployment.sh
# 注意: 本脚本不会删除数据卷，可安全重复执行
#
# 默认使用隔离验证环境（tongue-ict-verify / docker-compose.verify.yml / 18080），
# 与 docker-compose.verify.yml 中 TONGUE_BOOTSTRAP_PASSWORD 保持一致。
# 可通过环境变量覆盖目标项目、配置文件、端口以及管理员账号密码。

set -euo pipefail

# ---------------------------------------------------------------------------
# 配置（默认指向隔离验证环境，与 docker-compose.verify.yml 对齐）
# ---------------------------------------------------------------------------
COMPOSE_PROJECT="${COMPOSE_PROJECT:-tongue-ict-verify}"
COMPOSE_FILE="${COMPOSE_FILE:-docker-compose.verify.yml}"
APP_PORT="${APP_PORT:-18080}"

# 管理员账号：与 docker-compose.verify.yml 的
# TONGUE_BOOTSTRAP_USERNAME / TONGUE_BOOTSTRAP_PASSWORD 保持一致
VERIFY_ADMIN_USER="${VERIFY_ADMIN_USER:-admin}"
VERIFY_ADMIN_PASSWORD="${VERIFY_ADMIN_PASSWORD:-VerifyPass123!}"

# compose 命令前缀
DC="docker compose -p ${COMPOSE_PROJECT} -f ${COMPOSE_FILE}"

echo "=== 舌望家康 Docker Compose 部署验证 ==="
echo "目标项目      : ${COMPOSE_PROJECT}"
echo "Compose 配置  : ${COMPOSE_FILE}"
echo "应用端口      : ${APP_PORT}"
echo "管理员账号    : ${VERIFY_ADMIN_USER}"
echo "（密码来自 VERIFY_ADMIN_PASSWORD 环境变量，默认与验证 compose 一致）"
echo ""

# 1. 检查 Docker 和 Compose
echo "[1/7] 检查 Docker 环境..."
docker info > /dev/null 2>&1 || { echo "❌ Docker 未运行"; exit 1; }
docker compose version > /dev/null 2>&1 || { echo "❌ Docker Compose 不可用"; exit 1; }
echo "✅ Docker 和 Compose 可用"

# 2. 构建和启动（不删除数据卷）
echo "[2/7] 构建并启动服务..."
# 只停止旧容器，不删除数据卷（绝不使用 down -v）
${DC} down 2>/dev/null || true
${DC} up -d --build
echo "✅ 服务已启动"

# 3. 等待健康检查
echo "[3/7] 等待服务就绪..."
MAX_WAIT=180
WAITED=0
READY=0
while [ $WAITED -lt $MAX_WAIT ]; do
    if curl -sf "http://localhost:${APP_PORT}/api/v1/ready" > /dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 2
    WAITED=$((WAITED + 2))
done

if [ "$READY" -ne 1 ]; then
    echo "❌ 应用未在 ${MAX_WAIT}s 内就绪"
    ${DC} logs --tail=50 app
    exit 1
fi
echo "✅ 应用就绪 (等待 ${WAITED}s)"

# 4. 验证 PostgreSQL 连接
echo "[4/7] 验证 PostgreSQL..."
PG_READY=""
PG_READY=$(${DC} exec -T postgres pg_isready -U tongue -d tongue_health 2>&1) || true
if echo "$PG_READY" | grep -q "accepting"; then
    echo "✅ PostgreSQL 就绪"
else
    echo "❌ PostgreSQL 未就绪: $PG_READY"
    exit 1
fi

# 5. 验证 Redis 连接（不伪造成功，失败必须 exit 1）
echo "[5/7] 验证 Redis..."
REDIS_PING=""
REDIS_PING=$(${DC} exec -T redis redis-cli ping 2>&1) || true
if [ "$REDIS_PING" = "PONG" ]; then
    echo "✅ Redis 就绪"
else
    echo "❌ Redis 未就绪: $REDIS_PING"
    exit 1
fi

# 6. 数据持久化验证（创建业务记录→重启→重新登录→比较 ID 和 name）
echo "[6/7] 验证数据持久化..."

# 登录获取 token（失败必须 exit 1，不允许跳过）
LOGIN_RESP=""
LOGIN_RESP=$(curl -sf -X POST "http://localhost:${APP_PORT}/api/v1/auth/login" \
    -H "Content-Type: application/json" \
    -d "{\"username\":\"${VERIFY_ADMIN_USER}\",\"password\":\"${VERIFY_ADMIN_PASSWORD}\"}" 2>&1) || true

TOKEN=""
if [ -n "$LOGIN_RESP" ]; then
    TOKEN=$(echo "$LOGIN_RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['token'])" 2>/dev/null) || TOKEN=""
fi

if [ -z "$TOKEN" ]; then
    echo "❌ 无法获取登录 token（账号/密码与验证 compose 不一致或登录接口异常）"
    echo "   登录响应: ${LOGIN_RESP}"
    exit 1
fi

# 创建合成家庭成员
MEMBER_NAME="verify_persist_$(date +%s)"
CREATE_RESP=""
CREATE_RESP=$(curl -sf -X POST "http://localhost:${APP_PORT}/api/v1/members" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer ${TOKEN}" \
    -d "{\"name\":\"${MEMBER_NAME}\",\"nickname\":\"验证持久化\"}" 2>&1) || true

MEMBER_ID=""
if [ -n "$CREATE_RESP" ]; then
    MEMBER_ID=$(echo "$CREATE_RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['id'])" 2>/dev/null) || MEMBER_ID=""
fi

if [ -z "$MEMBER_ID" ]; then
    echo "❌ 无法创建合成成员，持久化验证无法继续"
    echo "   创建响应: ${CREATE_RESP}"
    exit 1
fi

echo "  创建成员: ${MEMBER_NAME} (id=${MEMBER_ID})"

# 重启应用容器（不删除数据卷）
echo "  重启应用容器..."
${DC} restart app
sleep 15

# 等待应用就绪
WAITED=0
READY=0
while [ $WAITED -lt 60 ]; do
    if curl -sf "http://localhost:${APP_PORT}/api/v1/ready" > /dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 2
    WAITED=$((WAITED + 2))
done

if [ "$READY" -ne 1 ]; then
    echo "❌ 重启后应用未在 60s 内就绪"
    ${DC} logs --tail=50 app
    exit 1
fi

# 重新登录（失败必须 exit 1）
LOGIN_RESP2=""
LOGIN_RESP2=$(curl -sf -X POST "http://localhost:${APP_PORT}/api/v1/auth/login" \
    -H "Content-Type: application/json" \
    -d "{\"username\":\"${VERIFY_ADMIN_USER}\",\"password\":\"${VERIFY_ADMIN_PASSWORD}\"}" 2>&1) || true

TOKEN2=""
if [ -n "$LOGIN_RESP2" ]; then
    TOKEN2=$(echo "$LOGIN_RESP2" | python3 -c "import sys,json; print(json.load(sys.stdin)['data']['token'])" 2>/dev/null) || TOKEN2=""
fi

if [ -z "$TOKEN2" ]; then
    echo "❌ 重启后无法登录"
    echo "   登录响应: ${LOGIN_RESP2}"
    exit 1
fi

# 查询成员列表，确认创建的成员仍在（按 ID 和 name 同时比对）
MEMBERS_RESP=""
MEMBERS_RESP=$(curl -sf "http://localhost:${APP_PORT}/api/v1/members" \
    -H "Authorization: Bearer ${TOKEN2}" 2>&1) || true

if [ -z "$MEMBERS_RESP" ]; then
    echo "❌ 查询成员列表失败（空响应）"
    exit 1
fi

# 成员列表接口返回 data 直接是列表，不能用 data.get('items')
# 同时比较 id 和 name，避免同名误判
PERSIST_OK=$(echo "$MEMBERS_RESP" | MEMBER_ID="${MEMBER_ID}" MEMBER_NAME="${MEMBER_NAME}" python3 -c "
import sys, json, os
data = json.load(sys.stdin)
members = data.get('data', []) if isinstance(data, dict) else data
target_id = os.environ.get('MEMBER_ID', '')
target_name = os.environ.get('MEMBER_NAME', '')
matched = False
for m in members or []:
    if str(m.get('id', '')) == str(target_id) and m.get('name', '') == target_name:
        matched = True
        break
print('1' if matched else '0')
" 2>/dev/null) || PERSIST_OK="0"

if [ "$PERSIST_OK" = "1" ]; then
    echo "✅ 数据持久化验证通过（重启后成员 ${MEMBER_NAME} (id=${MEMBER_ID}) 仍在）"
else
    echo "❌ 数据持久化验证失败（重启后成员 ${MEMBER_NAME} (id=${MEMBER_ID}) 不存在）"
    exit 1
fi

# 7. 验证限流后端
echo "[7/7] 验证限流后端..."
RATE_LIMIT_INFO=""
RATE_LIMIT_INFO=$(${DC} logs app 2>&1 | grep -o "Redis存储后端已启用\|使用进程内内存存储" | tail -1) || true
if [ "$RATE_LIMIT_INFO" = "Redis存储后端已启用" ]; then
    echo "✅ 限流后端: Redis（共享限流）"
elif [ "$RATE_LIMIT_INFO" = "使用进程内内存存储" ]; then
    echo "⚠️  限流后端: 内存（非 Redis 共享限流，多进程间不共享计数）"
    echo "   注意: 这不是 Redis 共享限流通过，仅内存兜底模式。"
else
    echo "⚠️  限流后端: 未确定（未在日志中识别到 Redis/内存标记）"
fi

echo ""
echo "=== 部署验证完成 ==="
echo "应用: http://localhost:${APP_PORT}"
echo "API文档: http://localhost:${APP_PORT}/docs"
echo ""
echo "停止服务: docker compose -p ${COMPOSE_PROJECT} -f ${COMPOSE_FILE} down"
echo "查看日志: docker compose -p ${COMPOSE_PROJECT} -f ${COMPOSE_FILE} logs -f app"
echo ""
echo "注意: 数据卷已保留，不会自动清除。"
echo "如需清除数据: docker compose -p ${COMPOSE_PROJECT} -f ${COMPOSE_FILE} down -v"

exit 0