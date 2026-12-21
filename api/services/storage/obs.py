# -*- coding: utf-8 -*-
"""华为云 OBS 对象存储后端

使用 esdk-obs-python SDK（pip install esdk-obs-python，导入名 `obs`）。
文档: https://support.huaweicloud.com/sdk-python-devg-obs/obs-python-devg-0001.html

设计要点：
1. SDK 在 __init__ 中懒加载，未安装时抛 ImportError 并日志提示。
2. 对象键（key）使用相对路径，正斜杠分隔，与本地后端语义一致。
3. 上传用 putContent（字节数据），下载用 getObject，删除用 deleteObject。
4. get_url 生成签名 URL（默认 1 小时有效），供前端直接访问 OBS。
"""
import logging
from pathlib import Path
from typing import Optional

from api.config import settings

logger = logging.getLogger(__name__)


class ObsStorage:
    """华为云 OBS 对象存储"""

    def __init__(self):
        try:
            from obs import ObsClient  # esdk-obs-python
        except ImportError:
            logger.error("[OBS] esdk-obs-python 未安装，请执行 pip install esdk-obs-python")
            raise
        if not settings.obs_access_key or not settings.obs_secret_key or not settings.obs_endpoint:
            raise ValueError("[OBS] 配置不完整：需要 obs_access_key/obs_secret_key/obs_endpoint")
        self._client = ObsClient(
            access_key_id=settings.obs_access_key,
            secret_access_key=settings.obs_secret_key,
            server=settings.obs_endpoint,
        )
        self._bucket = settings.obs_bucket
        if not self._bucket:
            raise ValueError("[OBS] obs_bucket 未配置")
        logger.info(f"[OBS] 存储后端已启用: bucket={self._bucket}, endpoint={settings.obs_endpoint}")

    @staticmethod
    def _key(relative_path: str) -> str:
        """将相对路径转为 OBS 对象键（正斜杠分隔）"""
        return relative_path.replace("\\", "/")

    def save(self, data: bytes, relative_path: str) -> str:
        """上传字节数据到 OBS，返回对象键

        Args:
            data: 文件字节数据
            relative_path: 相对路径（如 "original/20260804/abc.jpg"）

        Returns:
            对象键（与 relative_path 一致，正斜杠分隔）
        """
        key = self._key(relative_path)
        # putContent 接受字符串；二进制安全用 latin-1 编解码
        resp = self._client.putContent(self._bucket, key, data.decode("latin-1"))
        if resp.status < 300:
            return key
        raise IOError(f"OBS 上传失败: status={resp.status}, reason={resp.reason}, "
                      f"msg={getattr(resp, 'errorMessage', '')}")

    def save_file(self, src_path: Path, relative_path: str) -> str:
        """从本地文件路径上传到 OBS"""
        key = self._key(relative_path)
        resp = self._client.putFile(self._bucket, key, str(src_path))
        if resp.status < 300:
            return key
        raise IOError(f"OBS 上传文件失败: status={resp.status}, reason={resp.reason}, "
                      f"msg={getattr(resp, 'errorMessage', '')}")

    def read(self, relative_path: str) -> bytes:
        """从 OBS 下载文件字节数据"""
        key = self._key(relative_path)
        resp = self._client.getObject(self._bucket, key)
        if resp.status < 300:
            body = resp.body.read()
            # SDK 返回的字节流可能为 bytes 或 str
            if isinstance(body, str):
                return body.encode("latin-1")
            return body
        raise IOError(f"OBS 下载失败: status={resp.status}, reason={resp.reason}, "
                      f"msg={getattr(resp, 'errorMessage', '')}")

    def delete(self, relative_path: str) -> bool:
        """从 OBS 删除文件，返回是否成功"""
        key = self._key(relative_path)
        resp = self._client.deleteObject(self._bucket, key)
        return resp.status < 300

    def exists(self, relative_path: str) -> bool:
        """检查文件是否存在（HEAD 请求）"""
        key = self._key(relative_path)
        resp = self._client.headObject(self._bucket, key)
        return resp.status < 300

    def get_url(self, relative_path: str) -> str:
        """生成临时访问 URL（签名 URL，默认 1 小时有效）

        前端可直接用此 URL 访问 OBS 对象，无需经过应用服务器代理。
        """
        key = self._key(relative_path)
        resp = self._client.createSignedUrl(
            "GET", self._bucket, key, expires=3600
        )
        return resp.signedUrl

    def full_path(self, relative_path: str) -> Path:
        """OBS 后端没有本地路径概念，调用此方法表明调用方需要适配"""
        raise NotImplementedError("OBS 存储后端不支持本地路径访问，请使用 get_url/read 方法")