# -*- coding: utf-8 -*-
"""
pytest 共享配置：在任何 api.* 模块被 import 之前，
把数据根目录指向临时目录，并固定测试用密钥与初始账号，
避免测试读写真实数据库（D:/本地数据库）。
"""
import os
import tempfile

_TMP_ROOT = tempfile.mkdtemp(prefix="tongue_test_")

os.environ["TONGUE_DATA_ROOT"] = _TMP_ROOT
os.environ["TONGUE_SECRET_KEY"] = "pytest-secret-key"
os.environ["TONGUE_BOOTSTRAP_USERNAME"] = "admin"
os.environ["TONGUE_BOOTSTRAP_PASSWORD"] = "testpass123"
os.environ["TONGUE_REGISTRATION_INVITE_HASH"] = ""  # 测试不读取真实部署的邀请码配置
os.environ["TONGUE_RATE_LIMIT_ENABLED"] = "false"  # 限流不干扰功能测试
# 测试环境默认关闭用户同意校验，避免破坏现有不感知同意流程的测试。
# 同意流程的专项测试（test_consent_flow.py）会通过 monkeypatch 显式启用。
os.environ["TONGUE_REQUIRE_USER_CONSENT"] = "false"

# --- 假模型权重（P2 全链路测试）---
# 现场生成随机初始化的 U-Net + 多任务模型，让 分割→分类→诊断 在 CI 真实跑通。
# 假分割模型恒输出全图掩码，故放宽舌体面积上限；TONGUE_FAKE_WEIGHTS 供
# 个别只有真实权重才能验证的用例（如拒诊）识别并跳过。
_TMP_WEIGHTS = os.path.join(_TMP_ROOT, "weights")
os.environ["TONGUE_WEIGHTS_DIR"] = _TMP_WEIGHTS
os.environ["TONGUE_MAX_TONGUE_AREA_RATIO"] = "1.0"
os.environ["TONGUE_FAKE_WEIGHTS"] = "1"

try:
    import torch  # noqa: F401
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from api.tests.fake_models import ensure_fake_weights
    ensure_fake_weights(_TMP_WEIGHTS)
except ImportError:
    pass  # 无 torch 的环境（极少数）维持原有 skip 行为
