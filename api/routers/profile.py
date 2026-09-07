# -*- coding: utf-8 -*-
"""
个人档案 & 家庭成员 & 历史记录 & 舌象指纹 & 健康提醒 接口

GET  /api/v1/members               成员列表
POST /api/v1/members               添加成员
PUT  /api/v1/members/{id}          更新成员
DELETE /api/v1/members/{id}        删除成员

GET  /api/v1/members/{id}/profile  读取成员档案
PUT  /api/v1/members/{id}/profile  更新成员档案

GET  /api/v1/history               历史记录列表（?member_id=）
GET  /api/v1/history/{id}          历史记录详情
DELETE /api/v1/history/{id}        删除历史记录

GET  /api/v1/trend                 趋势数据（?member_id=）

GET  /api/v1/members/{id}/fingerprint  舌象指纹
GET  /api/v1/members/{id}/alerts       健康提醒
"""
from fastapi import APIRouter
from pydantic import BaseModel
from typing import Optional

from api.services import database

router = APIRouter()


# ============================================================
#  请求模型
# ============================================================

class MemberCreate(BaseModel):
    name: str
    nickname: str = ""
    age: Optional[int] = None
    gender: str = ""
    health_focus: str = ""


class MemberUpdate(BaseModel):
    name: Optional[str] = None
    nickname: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    health_focus: Optional[str] = None


# ============================================================
#  家庭成员管理
# ============================================================

@router.get("/api/v1/members")
async def get_members():
    """获取所有家庭成员"""
    members = database.get_members()
    return {"code": 0, "message": "ok", "data": members}


@router.post("/api/v1/members")
async def add_member(req: MemberCreate):
    """添加家庭成员"""
    member = database.add_member(
        name=req.name, nickname=req.nickname, age=req.age,
        gender=req.gender, health_focus=req.health_focus,
    )
    return {"code": 0, "message": "ok", "data": member}


@router.put("/api/v1/members/{member_id}")
async def update_member(member_id: int, req: MemberUpdate):
    """更新成员信息"""
    existing = database.get_member(member_id)
    if not existing:
        return {"code": 404, "message": "成员不存在", "data": None}

    member = database.update_member(
        member_id=member_id,
        name=req.name if req.name is not None else existing["name"],
        nickname=req.nickname if req.nickname is not None else existing.get("nickname", ""),
        age=req.age if req.age is not None else existing.get("age"),
        gender=req.gender if req.gender is not None else existing.get("gender", ""),
        health_focus=req.health_focus if req.health_focus is not None else existing.get("health_focus", ""),
    )
    return {"code": 0, "message": "ok", "data": member}


@router.delete("/api/v1/members/{member_id}")
async def delete_member(member_id: int):
    """删除家庭成员（不允许删除默认成员 id=1）"""
    if member_id == 1:
        return {"code": 400, "message": "默认成员不可删除", "data": None}
    success = database.delete_member(member_id)
    if not success:
        return {"code": 404, "message": "成员不存在", "data": None}
    return {"code": 0, "message": "ok", "data": None}


# ============================================================
#  成员档案（兼容旧接口）
# ============================================================

@router.get("/api/v1/profile")
async def get_profile(member_id: int = 1):
    """读取成员档案"""
    member = database.get_member(member_id)
    if not member:
        return {"code": 404, "message": "成员不存在", "data": None}
    return {"code": 0, "message": "ok", "data": member}


@router.put("/api/v1/profile")
async def update_profile(req: MemberCreate, member_id: int = 1):
    """更新成员档案"""
    member = database.update_member(
        member_id=member_id,
        name=req.name, nickname=req.nickname, age=req.age,
        gender=req.gender, health_focus=req.health_focus,
    )
    if not member:
        return {"code": 404, "message": "成员不存在", "data": None}
    return {"code": 0, "message": "ok", "data": member}


# ============================================================
#  历史记录
# ============================================================

@router.get("/api/v1/history")
async def get_history(limit: int = 50, member_id: int = None):
    """获取历史记录列表，可按成员筛选"""
    records = database.get_history_list(limit=limit, member_id=member_id)
    return {"code": 0, "message": "ok", "data": records}


@router.get("/api/v1/history/{history_id}")
async def get_history_detail(history_id: int):
    """获取单条历史记录详情"""
    record = database.get_history_detail(history_id)
    if not record:
        return {"code": 404, "message": "记录不存在", "data": None}
    return {"code": 0, "message": "ok", "data": record}


@router.delete("/api/v1/history/{history_id}")
async def delete_history(history_id: int):
    """删除一条历史记录"""
    success = database.delete_history(history_id)
    if not success:
        return {"code": 404, "message": "记录不存在", "data": None}
    return {"code": 0, "message": "ok", "data": None}


# ============================================================
#  趋势
# ============================================================

@router.get("/api/v1/trend")
async def get_trend(limit: int = 20, member_id: int = None):
    """获取趋势数据，可按成员筛选"""
    records = database.get_trend(limit=limit, member_id=member_id)
    return {"code": 0, "message": "ok", "data": records}


@router.get("/api/v1/trend/evolution")
async def get_trend_evolution(member_id: int = None):
    """舌象演化轨迹分析 + EWMA 趋势预测（创新点）

    基于历史记录做纵向分析：
    1. evolution_trace: 每次诊断的 4 维特征序列
    2. transitions: 特征状态转移统计
    3. ewma_forecast: EWMA(alpha=0.5) 预测下一周期特征走向
    4. stability_score: 舌象稳定度评分（100 分制）
    5. key_insights: 规则生成的关键洞察文案
    """
    records = database.get_trend(limit=30, member_id=member_id)

    FEAT_NUM = {
        'color': {'white': 0, 'red': 1, 'crimson': 2},
        'coated': {'nocoated': 0, 'white': 1, 'yellow': 2},
        'crack': {'normal': 0, 'crack': 1},
        'indent': {'normal': 0, 'indentation': 1},
    }
    FEAT_CN = {'color': '舌色', 'coated': '苔色', 'crack': '裂纹', 'indent': '齿痕'}

    if not records:
        return {"code": 0, "message": "ok", "data": {
            "evolution_trace": [], "transitions": [], "ewma_forecast": {},
            "stability_score": None, "key_insights": [],
        }}

    # 1) 演化轨迹
    evolution_trace = []
    for r in records:
        evolution_trace.append({
            'date': r.get('created_at', ''),
            'color': {'name': r.get('color_name', ''), 'raw': r.get('color_raw', '')},
            'coated': {'name': r.get('coated_name', ''), 'raw': r.get('coated_raw', '')},
            'crack': {'name': r.get('crack_name', ''), 'raw': r.get('crack_raw', '')},
            'indent': {'name': r.get('indent_name', ''), 'raw': r.get('indent_raw', '')},
            'constitution': r.get('constitution', ''),
        })

    # 2) 状态转移统计
    transitions = []
    for feat in FEAT_NUM:
        seq = [t[feat]['raw'] for t in evolution_trace if t[feat]['raw']]
        changes = sum(1 for i in range(1, len(seq)) if seq[i] != seq[i - 1])
        transitions.append({
            'feature': feat, 'feature_cn': FEAT_CN[feat],
            'changes': changes, 'records': len(seq),
        })

    # 3) EWMA 趋势预测 (alpha=0.5)
    ewma_forecast = {}
    for feat, mapping in FEAT_NUM.items():
        seq = [mapping.get(t[feat]['raw']) for t in evolution_trace if t[feat]['raw'] in mapping]
        if len(seq) < 2:
            continue
        alpha = 0.5
        ew = seq[0]
        for v in seq[1:]:
            ew = alpha * v + (1 - alpha) * ew
        prev = ew
        # 再往前一步的 EWMA（去掉最后一点重算一次）
        ew2 = seq[0]
        for v in seq[1:-1]:
            ew2 = alpha * v + (1 - alpha) * ew2
        diff = ew - ew2
        if diff > 0.08:
            direction, dir_cn = 'up', '上升'
        elif diff < -0.08:
            direction, dir_cn = 'down', '下降'
        else:
            direction, dir_cn = 'flat', '平稳'
        note = {
            'color': {0: '趋向淡白(血虚)', 1: '保持淡红(平和)', 2: '趋向深红(热盛)'},
            'coated': {0: '趋向无苔(阴虚)', 1: '保持白苔(正常)', 2: '趋向黄苔(湿热)'},
            'crack': {1: '裂纹风险升高', 0: '裂纹趋于恢复'},
            'indent': {1: '齿痕风险升高', 0: '齿痕趋于恢复'},
        }[feat]
        last_val = seq[-1]
        ewma_forecast[feat] = {
            'direction': direction, 'direction_cn': dir_cn,
            'ewma_value': round(ew, 3),
            'last_value': mapping.get(evolution_trace[-1][feat]['raw'], last_val),
            'note': note.get(direction == 'up' and last_val or last_val,
                             note.get(last_val, '趋势平稳')),
        }
        # 简化 note：平稳态/异常态分别给解释
        key = last_val if direction != 'down' else last_val
        ewma_forecast[feat]['note'] = note.get(key, '变化趋势{:s}'.format(dir_cn))
        if direction == 'flat':
            abnormal_keys = {'crack': 1, 'indent': 1, 'color': 2, 'coated': 2}
            if abnormal_keys.get(feat) == key:
                ewma_forecast[feat]['note'] = '%s持续存在，需关注' % FEAT_CN[feat]
            else:
                ewma_forecast[feat]['note'] = '%s平稳，维持现状' % FEAT_CN[feat]

    # 4) 稳定度评分
    total_changes = sum(t['changes'] for t in transitions)
    max_changes = max(1, 4 * (len(evolution_trace) - 1))
    stability_score = round(100 * (1 - total_changes / max_changes), 1)

    # 5) 关键洞察
    key_insights = []
    recent = evolution_trace[-2:]
    if len(recent) >= 2:
        if all(t['indent']['raw'] == 'indentation' for t in recent):
            key_insights.append('近2次舌诊齿痕持续出现，提示脾虚湿困倾向，建议减少生冷食物、规律作息。')
        if all(t['coated']['raw'] == 'yellow' for t in recent):
            key_insights.append('近2次舌诊苔色持续偏黄，提示体内热象或湿热，建议饮食清淡、多饮温水。')
        if all(t['crack']['raw'] == 'crack' for t in recent):
            key_insights.append('近2次舌诊裂纹持续存在，提示阴液亏虚倾向，建议养阴润燥、避免熬夜。')
        if all(t['color']['raw'] == 'crimson' for t in recent):
            key_insights.append('近2次舌诊舌色持续深红，提示热盛或阴虚火旺，建议及时就诊中医师辨证。')
    for feat, f in ewma_forecast.items():
        if f['direction'] == 'up':
            key_insights.append('EWMA 预测下周期%s风险可能升高，请保持规律作息、清淡饮食。' % FEAT_CN[feat])
    if stability_score >= 90 and len(evolution_trace) >= 3:
        key_insights.append('舌象整体稳定度 %s 分，健康状态平稳，继续保持当前生活方式。' % stability_score)

    return {"code": 0, "message": "ok", "data": {
        "evolution_trace": evolution_trace,
        "transitions": transitions,
        "ewma_forecast": ewma_forecast,
        "stability_score": stability_score,
        "key_insights": key_insights[:5],
    }}


# ============================================================
#  舌象指纹
# ============================================================

@router.get("/api/v1/members/{member_id}/fingerprint")
async def get_fingerprint(member_id: int):
    """获取成员的舌象特征档案（舌象指纹）"""
    fp = database.get_fingerprint(member_id)
    return {"code": 0, "message": "ok", "data": fp}


# ============================================================
#  健康提醒
# ============================================================

@router.get("/api/v1/members/{member_id}/alerts")
async def get_alerts(member_id: int):
    """获取成员的健康提醒"""
    alerts = database.get_alerts(member_id)
    return {"code": 0, "message": "ok", "data": alerts}
