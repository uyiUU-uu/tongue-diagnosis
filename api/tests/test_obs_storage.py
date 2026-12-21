# -*- coding: utf-8 -*-
"""测试存储抽象层（本地 + OBS）

覆盖：
1. LocalStorage 基本读写删
2. LocalStorage URL 生成（original/segmented 两种前缀）
3. 存储工厂根据 storage_backend 选择后端
4. ObsStorage 配置校验与基本操作（mock obs SDK）

注意：
- image_dir 是 Settings 的 @property（= data_root / "images"），无 setter，
  测试中通过修改 data_root 间接控制 image_dir。
- 环境未安装 esdk-obs-python，OBS 用例通过 sys.modules 注入 mock obs 模块。
"""
import asyncio
import importlib
import sys
import types
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest


# ==================== LocalStorage ====================

def test_local_storage_save_read_delete(tmp_path, monkeypatch):
    """本地存储：保存 → 读取 → 删除完整链路"""
    from api.config import settings
    # image_dir = data_root / "images"，设置 data_root 即可
    monkeypatch.setattr(settings, "data_root", tmp_path)
    image_dir = settings.image_dir  # tmp_path / "images"

    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    data = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    rel = "original/20260804/abc.jpg"

    # save
    saved = storage.save(data, rel)
    assert saved == rel
    assert (image_dir / rel).read_bytes() == data

    # exists
    assert storage.exists(rel) is True
    assert storage.exists("original/20260804/nonexistent.jpg") is False

    # read
    assert storage.read(rel) == data

    # delete
    assert storage.delete(rel) is True
    assert storage.exists(rel) is False
    # 再删一次返回 False
    assert storage.delete(rel) is False


def test_local_storage_url_original():
    """本地存储 original 类型 URL 为 /uploads/{date}/{filename}"""
    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    # URL 生成不依赖 image_dir 具体值
    assert storage.get_url("original/20260804/abc.jpg") == "/uploads/20260804/abc.jpg"


def test_local_storage_url_derived():
    """本地存储 derived 类型 URL 为 /uploads/{kind}/{date}/{filename}"""
    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    assert storage.get_url("segmented/20260804/def.png") == "/uploads/segmented/20260804/def.png"
    assert storage.get_url("gradcam/20260804/ghi.png") == "/uploads/gradcam/20260804/ghi.png"


def test_local_storage_save_creates_parent_dirs(tmp_path, monkeypatch):
    """保存文件时自动创建父目录"""
    from api.config import settings
    monkeypatch.setattr(settings, "data_root", tmp_path)

    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    rel = "detection/20260804/sub/deep/test.jpg"
    storage.save(b"data", rel)
    assert (settings.image_dir / rel).exists()


def test_local_storage_full_path(tmp_path, monkeypatch):
    """full_path 返回本地绝对路径"""
    from api.config import settings
    monkeypatch.setattr(settings, "data_root", tmp_path)

    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    assert storage.full_path("original/20260804/abc.jpg") == settings.image_dir / "original/20260804/abc.jpg"


def test_local_storage_windows_backslash_url():
    """Windows 反斜杠路径也能正确生成 URL"""
    from api.services.storage.local import LocalStorage
    storage = LocalStorage()
    assert storage.get_url("original\\20260804\\abc.jpg") == "/uploads/20260804/abc.jpg"


# ==================== 存储工厂 ====================

def test_storage_factory_local(monkeypatch):
    """storage_backend=local 时返回 LocalStorage 实例"""
    from api.config import settings
    monkeypatch.setattr(settings, "storage_backend", "local")
    import api.services.storage as storage_pkg
    importlib.reload(storage_pkg)
    from api.services.storage.local import LocalStorage
    assert isinstance(storage_pkg.storage, LocalStorage)


def test_storage_factory_unknown_backend_falls_back_to_local(monkeypatch):
    """未知 backend 值时回退到 LocalStorage（不抛异常）"""
    from api.config import settings
    monkeypatch.setattr(settings, "storage_backend", "unknown")
    import api.services.storage as storage_pkg
    importlib.reload(storage_pkg)
    from api.services.storage.local import LocalStorage
    assert isinstance(storage_pkg.storage, LocalStorage)


# ==================== ObsStorage（mock obs SDK）====================

def _inject_mock_obs_module():
    """向 sys.modules 注入 mock 的 obs 模块，返回 mock ObsClient 类

    使用方式：
        _inject_mock_obs_module()
        # ... 测试 ...
        sys.modules.pop("obs", None)  # 清理
    """
    mock_module = types.ModuleType("obs")
    mock_client_cls = MagicMock(name="ObsClient")
    mock_module.ObsClient = mock_client_cls
    sys.modules["obs"] = mock_module
    return mock_module, mock_client_cls


def _setup_obs_settings(monkeypatch, **overrides):
    """设置 OBS 配置（默认完整配置）"""
    from api.config import settings
    defaults = {
        "obs_access_key": "ak",
        "obs_secret_key": "sk",
        "obs_endpoint": "obs.example.com",
        "obs_bucket": "test-bucket",
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        monkeypatch.setattr(settings, k, v)


def test_obs_storage_init_requires_complete_config(monkeypatch):
    """OBS 配置不完整时抛 ValueError"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch, obs_access_key="")
        from api.services.storage.obs import ObsStorage
        with pytest.raises(ValueError):
            ObsStorage()
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_init_missing_bucket(monkeypatch):
    """OBS bucket 未配置时抛 ValueError"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch, obs_bucket="")
        from api.services.storage.obs import ObsStorage
        with pytest.raises(ValueError):
            ObsStorage()
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_save_read_delete(monkeypatch):
    """OBS 存储：保存 → 读取 → 删除完整链路（mock SDK）"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        # 构造 mock client 实例
        mock_instance = MagicMock()
        mock_instance.putContent = MagicMock(return_value=MagicMock(status=200, reason="OK"))
        mock_instance.getObject = MagicMock(return_value=MagicMock(
            status=200, reason="OK", body=MagicMock(read=MagicMock(return_value=b"file-bytes"))
        ))
        mock_instance.deleteObject = MagicMock(return_value=MagicMock(status=204, reason="No Content"))
        mock_instance.headObject = MagicMock(return_value=MagicMock(status=200, reason="OK"))

        # patch ObsClient 构造函数返回我们的 mock_instance
        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()

            # save
            key = storage.save(b"file-bytes", "original/20260804/abc.jpg")
            assert key == "original/20260804/abc.jpg"
            mock_instance.putContent.assert_called_once()
            args = mock_instance.putContent.call_args
            assert args[0][0] == "test-bucket"
            assert args[0][1] == "original/20260804/abc.jpg"

            # read
            data = storage.read("original/20260804/abc.jpg")
            assert data == b"file-bytes"

            # delete
            assert storage.delete("original/20260804/abc.jpg") is True

            # exists
            assert storage.exists("original/20260804/abc.jpg") is True
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_save_failure_raises_ioerror(monkeypatch):
    """OBS 上传失败时抛 IOError"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        mock_instance = MagicMock()
        mock_instance.putContent = MagicMock(return_value=MagicMock(
            status=403, reason="Forbidden", errorMessage="AccessDenied"
        ))

        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()
            with pytest.raises(IOError):
                storage.save(b"data", "original/20260804/abc.jpg")
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_get_url_returns_signed_url(monkeypatch):
    """OBS get_url 返回签名 URL"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        mock_instance = MagicMock()
        mock_instance.createSignedUrl = MagicMock(return_value=MagicMock(
            signedUrl="https://obs.example.com/test-bucket/abc.jpg?signature=xxx"
        ))

        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()
            url = storage.get_url("original/20260804/abc.jpg")
            assert "signature=xxx" in url
            # 验证 createSignedUrl 参数
            args = mock_instance.createSignedUrl.call_args
            assert args[0][0] == "GET"
            assert args[0][1] == "test-bucket"
            assert args[0][2] == "original/20260804/abc.jpg"
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_full_path_not_supported(monkeypatch):
    """OBS 后端 full_path 抛 NotImplementedError"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        mock_instance = MagicMock()
        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()
            with pytest.raises(NotImplementedError):
                storage.full_path("original/20260804/abc.jpg")
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_windows_backslash_key(monkeypatch):
    """OBS 对象键使用正斜杠（Windows 反斜杠自动转换）"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        mock_instance = MagicMock()
        mock_instance.putContent = MagicMock(return_value=MagicMock(status=200, reason="OK"))

        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()
            storage.save(b"data", "original\\20260804\\abc.jpg")
            args = mock_instance.putContent.call_args
            # 对象键必须是正斜杠
            assert args[0][1] == "original/20260804/abc.jpg"
    finally:
        sys.modules.pop("obs", None)


def test_obs_storage_read_returns_bytes(monkeypatch):
    """OBS read 返回 bytes（SDK 返回 str 时自动编码）"""
    _inject_mock_obs_module()
    try:
        _setup_obs_settings(monkeypatch)

        mock_instance = MagicMock()
        # SDK 有时返回 str 而非 bytes
        mock_instance.getObject = MagicMock(return_value=MagicMock(
            status=200, reason="OK", body=MagicMock(read=MagicMock(return_value="latin-string"))
        ))

        with patch("obs.ObsClient", return_value=mock_instance):
            from api.services.storage.obs import ObsStorage
            storage = ObsStorage()
            data = storage.read("original/20260804/abc.jpg")
            assert isinstance(data, bytes)
            assert data == "latin-string".encode("latin-1")
    finally:
        sys.modules.pop("obs", None)