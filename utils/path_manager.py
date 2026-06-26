"""
UrbanFlow Path Guard (Step 2)
─────────────────────────────
Security / organisational wrapper around all file-I/O.

In **Colab / Jupyter** the allowed root is:
    /content/drive/MyDrive/UrbanFlow_Data

Locally the allowed root is the project's own `data/` directory.

Every public method resolves to an *absolute* path and raises
`PathGuardError` if the result falls outside the allowed root.
"""

import os
import sys
from pathlib import Path
from typing import Optional, Union


class PathGuardError(RuntimeError):
    """Raised when a script tries to write outside the allowed root."""


class PathGuard:
    """Singleton-style path validator bound to one allowed root."""

    def __init__(self, allowed_root: Optional[Union[Path, str]] = None):
        if allowed_root is not None:
            self._root = Path(allowed_root).resolve()
        elif self._is_cloud():
            # In Colab/Jupyter, we target the 'data' subfolder for consistency with config_utils
            self._root = Path("/content/drive/MyDrive/UrbanFlow_Data/data").resolve()
        else:
            # Local dev – fall back to the repo's own data/ folder
            self._root = (Path(__file__).resolve().parent.parent / "data").resolve()

        # Ensure the root actually exists (create if safe)
        self._root.mkdir(parents=True, exist_ok=True)

    # ──────────────── public helpers ────────────────

    def resolve(self, *parts: str) -> Path:
        """Join *parts* to the allowed root and validate the result."""
        target = (self._root / Path(*parts)).resolve()
        self._assert_inside(target)
        return target

    def ensure_dir(self, *parts: str) -> Path:
        """Like `resolve` but also `mkdir -p` the directory."""
        p = self.resolve(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def safe_open(self, *parts: str, mode: str = "r", **kw):
        """Open a file within the allowed root."""
        p = self.resolve(*parts)
        if "w" in mode or "a" in mode:
            p.parent.mkdir(parents=True, exist_ok=True)
        return open(p, mode, **kw)

    @property
    def root(self) -> Path:
        return self._root

    # ──────────────── private helpers ────────────────

    def _assert_inside(self, target: Path):
        try:
            target.resolve().relative_to(self._root)
        except ValueError:
            raise PathGuardError(
                f"Path escapes the allowed root!\n"
                f"  target : {target}\n"
                f"  root   : {self._root}"
            )

    @staticmethod
    def _is_cloud() -> bool:
        return "google.colab" in sys.modules or os.path.exists("/content/drive")


# ──────────────── convenience singleton ────────────────
_guard: Optional[PathGuard] = None


def get_guard(allowed_root: Optional[Union[Path, str]] = None) -> PathGuard:
    """Return (and lazily create) the project-wide PathGuard instance."""
    global _guard
    if _guard is None:
        _guard = PathGuard(allowed_root)
    return _guard
