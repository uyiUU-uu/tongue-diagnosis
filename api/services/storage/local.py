# -*- coding: utf-8 -*-
"""本地文件存储后端

保持与原有本地存储完全一致的行为：图片落在 settings.image_dir 下，
URL 形如 /uploads/{kind}/{date}/{filename}，由后端路由代理读取。
"""
import logging
from pathlib import Path

from api.config import settings

logger = logging.getLogger(__name__)


class LocalStorage:
    """本地文件系统存储

    所有 relative_path 形如 "original/20260804/abc.jpg" 或
    "segmented/20260804/def.png"，对应 settings.image_dir 下的子路径。
    """

    @property
    def root(self) -> Path:
        """存储根目录（= settings.image_dir）"""
        return settings.image_dir

    def _full(self, relative_path: str) -> Path:
        return self.root / relative_path

    def save(self, data: bytes, relative_path: str) -> str:
        """保存字节数据到本地文件，返回相对路径

        Args:
            data: 文件字节数据
            relative_path: 相对根目录的路径（如 "original/20260804/abc.jpg"）

        Returns:
            relative_path（与传入一致，便于上层登记）
        """
        full_path = self._full(relative_path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_bytes(data)
        return relative_path

    def save_file(self, src_path: Path, relative_path: str) -> str:
        """从本地路径复制/移动到存储位置（本地后端直接用原路径登记）

        对本地后端而言，调用方（tongue.py）已经把文件写到了 image_dir 下，
        此处只需返回相对路径即可，无需复制。
        """
        return relative_path

    def read(self, relative_path: str) -> bytes:
        """读取文件字节数据"""
        return self._full(relative_path).read_bytes()

    def delete(self, relative_path: str) -> bool:
        """删除文件，返回是否确实删除了文件"""
        full_path = self._full(relative_path)
        if full_path.exists():
            full_path.unlink()
            return True
        return False

    def exists(self, relative_path: str) -> bool:
        """检查文件是否存在"""
        return self._full(relative_path).exists()

    def get_url(self, relative_path: str) -> str:
        """获取访问 URL

        本地模式下返回由后端代理的相对 URL：
            original/20260804/abc.jpg -> /uploads/20260804/abc.jpg
            segmented/20260804/def.png -> /uploads/segmented/20260804/def.png
        """
        parts = Path(relative_path.replace("\\", "/")).parts
        if not parts:
            return "/uploads/"
        if parts[0] == "original":
            return "/uploads/" + "/".join(parts[1:])
        return "/uploads/" + "/".join(parts)

    def full_path(self, relative_path: str) -> Path:
        """返回本地绝对路径（仅供本地后端使用，OBS 后端会抛异常）"""
        return self._full(relative_path)