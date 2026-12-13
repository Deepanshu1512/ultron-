"""Controlled, workspace-restricted file intelligence without permanent deletion."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union


class FileManagerError(RuntimeError):
    """Base error for workspace file operations."""


class FileSecurityError(FileManagerError):
    """Raised when a path escapes approved workspaces or targets protected/secret files."""


class FileConfirmationError(FileManagerError):
    """Raised when overwriting an existing file is attempted without confirmation."""


SUPPORTED_TEXT_EXTENSIONS = frozenset(
    {
        ".txt",
        ".md",
        ".py",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".csv",
        ".log",
        ".ini",
        ".cfg",
        ".html",
        ".css",
        ".js",
        ".ts",
    }
)

_SECRET_FILENAMES = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
    }
)

_SECRET_EXTENSIONS = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx"})

_SKIP_SEARCH_DIRS = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"})

_PROTECTED_PREFIXES = (
    Path("C:/Windows"),
    Path("C:/Program Files"),
    Path("C:/Program Files (x86)"),
    Path("C:/ProgramData"),
)

_SECRET_CONTENT_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\b(?:api[_ -]?key|secret[_ -]?key|access[_ -]?token|password)\s*[:=]\s*\S+"),
)


@dataclass(frozen=True)
class FileEntry:
    """Metadata for a file or directory inside an approved workspace."""

    name: str
    path: str
    is_dir: bool
    size: int


class WorkspaceFileManager:
    """Perform safe, workspace-bounded file inspection and non-destructive mutations."""

    def __init__(self, allowed_roots: Optional[Sequence[Union[str, Path]]] = None) -> None:
        roots = allowed_roots if allowed_roots is not None else [Path.cwd()]
        resolved_roots: List[Path] = []
        for root in roots:
            resolved = Path(root).resolve()
            if self._is_protected_system_path(resolved):
                raise FileSecurityError("Approved workspace root cannot point inside protected system directories.")
            resolved_roots.append(resolved)
        if not resolved_roots:
            raise FileManagerError("At least one approved workspace root is required.")
        self._roots: List[Path] = resolved_roots

    @property
    def allowed_roots(self) -> List[Path]:
        return list(self._roots)

    def resolve_safe_path(self, target: Union[str, Path]) -> Path:
        """Resolve *target* inside approved workspace roots and block traversal/protected paths."""
        if not isinstance(target, (str, Path)) or not str(target).strip():
            raise FileManagerError("File path must be a non-empty string.")
        raw = Path(target)
        candidate = raw if raw.is_absolute() else (self._roots[0] / raw)
        try:
            resolved = candidate.resolve()
        except OSError as exc:
            raise FileSecurityError("Unable to resolve requested path safely.") from exc

        if self._is_protected_system_path(resolved):
            raise FileSecurityError("Access to protected system directories is denied.")

        if not any(resolved == root or resolved.is_relative_to(root) for root in self._roots):
            raise FileSecurityError("Path escapes approved workspace directories.")
        return resolved

    def list_directory(self, path: Union[str, Path] = ".") -> List[FileEntry]:
        """List immediate entries inside a workspace directory (non-recursive)."""
        directory = self.resolve_safe_path(path)
        if not directory.is_dir():
            raise FileManagerError("Target path is not a directory.")
        entries: List[FileEntry] = []
        for child in sorted(directory.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if self._is_secret_file(child):
                continue
            size = child.stat().st_size if child.is_file() else 0
            entries.append(
                FileEntry(
                    name=child.name,
                    path=str(child),
                    is_dir=child.is_dir(),
                    size=size,
                )
            )
        return entries

    def search_files(
        self,
        pattern: str,
        path: Union[str, Path] = ".",
        *,
        max_depth: int = 3,
        max_results: int = 50,
    ) -> List[FileEntry]:
        """Search filenames inside a bounded workspace depth without scanning the full OS."""
        if not isinstance(pattern, str) or not pattern.strip():
            raise FileManagerError("Search pattern must be a non-empty string.")
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or max_depth < 0 or max_depth > 6:
            raise FileManagerError("max_depth must be between 0 and 6.")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results <= 0:
            raise FileManagerError("max_results must be a positive integer.")

        root = self.resolve_safe_path(path)
        if not root.is_dir():
            raise FileManagerError("Search base path is not a directory.")

        clean_pattern = pattern.strip().lower()
        matches: List[FileEntry] = []
        for current_root, dirs, files in os.walk(root):
            current_path = Path(current_root)
            depth = len(current_path.relative_to(root).parts)
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_SEARCH_DIRS)
            if depth >= max_depth:
                dirs[:] = []

            for name in sorted(files):
                if not fnmatch.fnmatch(name.lower(), clean_pattern) and clean_pattern not in name.lower():
                    continue
                candidate = current_path / name
                if self._is_secret_file(candidate):
                    continue
                matches.append(
                    FileEntry(
                        name=name,
                        path=str(candidate),
                        is_dir=False,
                        size=candidate.stat().st_size,
                    )
                )
                if len(matches) >= max_results:
                    return matches
        return matches

    def read_text_file(self, path: Union[str, Path], *, max_bytes: int = 65536) -> str:
        """Read a supported workspace text file while blocking secret files and credential leaks."""
        file_path = self.resolve_safe_path(path)
        if self._is_secret_file(file_path):
            raise FileSecurityError("Refusing to read potential credential or key file.")
        if not file_path.is_file():
            raise FileManagerError("Target file does not exist.")
        if file_path.suffix.lower() not in SUPPORTED_TEXT_EXTENSIONS:
            raise FileManagerError(f"Unsupported text file type '{file_path.suffix or 'none'}'.")
        size = file_path.stat().st_size
        if size > max_bytes:
            raise FileManagerError(f"File size ({size} bytes) exceeds max_bytes ({max_bytes}).")
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise FileManagerError("File is not valid UTF-8 text.") from exc
        if self._contains_secret(content):
            raise FileSecurityError("Refusing to expose file content containing detected secrets.")
        return content

    def create_folder(self, path: Union[str, Path]) -> Path:
        """Create a directory inside an approved workspace and verify its existence."""
        folder = self.resolve_safe_path(path)
        folder.mkdir(parents=True, exist_ok=True)
        if not folder.is_dir():
            raise FileManagerError("Failed to verify created directory.")
        return folder

    def create_text_file(
        self,
        path: Union[str, Path],
        content: str,
        *,
        overwrite: bool = False,
        confirmed: bool = False,
    ) -> Path:
        """Create a workspace text file; overwriting existing files requires explicit confirmation."""
        if not isinstance(content, str):
            raise FileManagerError("File content must be a string.")
        file_path = self.resolve_safe_path(path)
        if self._is_secret_file(file_path):
            raise FileSecurityError("Refusing to create restricted secret/key filename.")
        if file_path.exists():
            if file_path.is_dir():
                raise FileManagerError("Target path is an existing directory.")
            if not overwrite:
                raise FileManagerError("File already exists; set overwrite=True with confirmation.")
            if not confirmed:
                raise FileConfirmationError("Explicit user confirmation is required to overwrite an existing file.")

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        if not file_path.is_file():
            raise FileManagerError("Failed to verify created file.")
        return file_path

    def copy_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        *,
        overwrite: bool = False,
        confirmed: bool = False,
    ) -> Path:
        """Copy a file inside approved workspaces."""
        src_path = self.resolve_safe_path(src)
        dst_path = self.resolve_safe_path(dst)
        if self._is_secret_file(src_path) or self._is_secret_file(dst_path):
            raise FileSecurityError("Refusing to copy credential or key files.")
        if not src_path.is_file():
            raise FileManagerError("Source file does not exist.")
        if dst_path.exists():
            if not overwrite:
                raise FileManagerError("Destination file already exists.")
            if not confirmed:
                raise FileConfirmationError("Explicit user confirmation is required to overwrite destination file.")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        if not dst_path.is_file():
            raise FileManagerError("Failed to verify copied file.")
        return dst_path

    def move_file(
        self,
        src: Union[str, Path],
        dst: Union[str, Path],
        *,
        overwrite: bool = False,
        confirmed: bool = False,
    ) -> Path:
        """Move a file inside approved workspaces."""
        src_path = self.resolve_safe_path(src)
        dst_path = self.resolve_safe_path(dst)
        if self._is_secret_file(src_path) or self._is_secret_file(dst_path):
            raise FileSecurityError("Refusing to move credential or key files.")
        if not src_path.is_file():
            raise FileManagerError("Source file does not exist.")
        if dst_path.exists():
            if not overwrite:
                raise FileManagerError("Destination file already exists.")
            if not confirmed:
                raise FileConfirmationError("Explicit user confirmation is required to overwrite destination file.")
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src_path), str(dst_path))
        if not dst_path.is_file():
            raise FileManagerError("Failed to verify moved file.")
        return dst_path

    def rename_file(
        self,
        src: Union[str, Path],
        new_name: str,
        *,
        overwrite: bool = False,
        confirmed: bool = False,
    ) -> Path:
        """Rename a file within its parent directory inside approved workspaces."""
        if not isinstance(new_name, str) or not new_name.strip():
            raise FileManagerError("new_name must be a non-empty filename.")
        if "/" in new_name or "\\" in new_name or new_name in {".", ".."}:
            raise FileSecurityError("new_name must be a plain filename without path separators.")
        src_path = self.resolve_safe_path(src)
        return self.move_file(
            src_path,
            src_path.parent / new_name.strip(),
            overwrite=overwrite,
            confirmed=confirmed,
        )

    @staticmethod
    def _is_protected_system_path(path: Path) -> bool:
        for prefix in _PROTECTED_PREFIXES:
            try:
                resolved_prefix = prefix.resolve()
                if path == resolved_prefix or path.is_relative_to(resolved_prefix):
                    return True
            except OSError:
                continue
        return False

    @staticmethod
    def _is_secret_file(path: Path) -> bool:
        name = path.name.lower()
        if name in _SECRET_FILENAMES or name.startswith(".env."):
            return True
        return path.suffix.lower() in _SECRET_EXTENSIONS

    @staticmethod
    def _contains_secret(content: str) -> bool:
        return any(pattern.search(content) for pattern in _SECRET_CONTENT_PATTERNS)
