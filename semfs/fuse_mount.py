"""Virtual FUSE filesystem projection & portable OS symlink materializer for semfs."""

from __future__ import annotations

import errno
import os
import stat
import time
from pathlib import Path
from typing import Any

from .index import SemanticIndex, SemanticMatch

README_TEXT = (
    "semfs — Local-First Semantic File System\n"
    "Browse /query/<your-meaning-query>/ to see dynamically ranked symlinks to matching files.\n"
).encode("utf-8")


class VirtualSemFS:
    """POSIX-like virtual filesystem tree backing both FUSE mounts and unit tests."""

    def __init__(self, index: SemanticIndex, *, top_k: int = 10):
        self.index = index
        self.top_k = top_k
        self._now = time.time()
        self._query_cache: dict[str, dict[str, SemanticMatch]] = {}

    def _resolve_query(self, slug: str) -> dict[str, SemanticMatch]:
        matches = self.index.query(slug, top_k=self.top_k)
        mapping = {m.symlink_name(i + 1): m for i, m in enumerate(matches)}
        self._query_cache[slug] = mapping
        return mapping

    def getattr(self, path: str) -> dict[str, Any]:
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts or parts == ["query"] or (len(parts) == 2 and parts[0] == "query"):
            return {
                "st_mode": stat.S_IFDIR | 0o555,
                "st_nlink": 2,
                "st_size": 0,
                "st_ctime": self._now,
                "st_mtime": self._now,
                "st_atime": self._now,
            }
        if parts == ["README.txt"]:
            return {
                "st_mode": stat.S_IFREG | 0o444,
                "st_nlink": 1,
                "st_size": len(README_TEXT),
                "st_ctime": self._now,
                "st_mtime": self._now,
                "st_atime": self._now,
            }
        if len(parts) == 3 and parts[0] == "query":
            mapping = self._query_cache.get(parts[1]) or self._resolve_query(parts[1])
            if parts[2] in mapping:
                target = mapping[parts[2]].abs_path
                return {
                    "st_mode": stat.S_IFLNK | 0o777,
                    "st_nlink": 1,
                    "st_size": len(target),
                    "st_ctime": self._now,
                    "st_mtime": self._now,
                    "st_atime": self._now,
                }
        raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    def readdir(self, path: str) -> list[str]:
        parts = [p for p in path.strip("/").split("/") if p]
        if not parts:
            return [".", "..", "README.txt", "query"]
        if parts == ["query"]:
            return [".", "..", *sorted(self._query_cache.keys())]
        if len(parts) == 2 and parts[0] == "query":
            mapping = self._resolve_query(parts[1])
            return [".", "..", *mapping.keys()]
        raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    def readlink(self, path: str) -> str:
        parts = [p for p in path.strip("/").split("/") if p]
        if len(parts) == 3 and parts[0] == "query":
            mapping = self._query_cache.get(parts[1]) or self._resolve_query(parts[1])
            if parts[2] in mapping:
                return mapping[parts[2]].abs_path
        raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    def read(self, path: str, size: int, offset: int) -> bytes:
        if path == "/README.txt":
            return README_TEXT[offset : offset + size]
        raise OSError(errno.ENOENT, os.strerror(errno.ENOENT), path)


def materialize_query_folder(index: SemanticIndex, query: str, dest_dir: str | Path, *, top_k: int = 10) -> list[Path]:
    """Create a real directory of OS symlinks for a semantic query (works without /dev/fuse)."""
    out_dir = Path(dest_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for child in out_dir.iterdir():
        if child.is_symlink():
            child.unlink()

    created: list[Path] = []
    for rank, match in enumerate(index.query(query, top_k=top_k), start=1):
        link_path = out_dir / match.symlink_name(rank)
        link_path.symlink_to(match.abs_path)
        created.append(link_path)
    return created


def mount_fuse(index: SemanticIndex, mountpoint: str | Path, *, foreground: bool = True) -> None:
    """Mount SemFS via fusepy if installed and /dev/fuse is available."""
    try:
        from fuse import FUSE, FuseOSError, Operations  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "fusepy is not installed. Install with `pip install 'semfs[fuse]'`, "
            "or use `semfs materialize` / `semfs serve` without FUSE."
        ) from exc

    vfs = VirtualSemFS(index)

    class _FuseAdapter(Operations):
        def getattr(self, path: str, fh: Any = None) -> dict[str, Any]:
            try:
                return vfs.getattr(path)
            except OSError as e:
                raise FuseOSError(e.errno or errno.ENOENT)

        def readdir(self, path: str, fh: Any) -> list[str]:
            try:
                return vfs.readdir(path)
            except OSError as e:
                raise FuseOSError(e.errno or errno.ENOENT)

        def readlink(self, path: str) -> str:
            try:
                return vfs.readlink(path)
            except OSError as e:
                raise FuseOSError(e.errno or errno.ENOENT)

        def read(self, path: str, size: int, offset: int, fh: Any) -> bytes:
            try:
                return vfs.read(path, size, offset)
            except OSError as e:
                raise FuseOSError(e.errno or errno.ENOENT)

    Path(mountpoint).mkdir(parents=True, exist_ok=True)
    FUSE(_FuseAdapter(), str(mountpoint), nothreads=True, foreground=foreground, ro=True)
