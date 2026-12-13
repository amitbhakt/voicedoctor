"""Fast pruned filesystem traversal shared across scanners."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

DEFAULT_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".next",
        ".nuxt",
        "dist",
        "build",
        ".tox",
        "site-packages",
    }
)


def walk_pruned_files(
    root: Path,
    *,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    skip_vendored_pipecat: bool = True,
) -> Iterator[Path]:
    """Yield files under `root`, pruning ignored directories before descending."""
    if root.is_file():
        yield root
        return

    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        kept: list[str] = []
        for d in sorted(dirnames):
            if d in skip_dirs:
                continue
            if skip_vendored_pipecat and d == "pipecat" and (Path(dirpath) / d / "src" / "pipecat").is_dir():
                continue
            kept.append(d)
        dirnames[:] = kept
        for fname in sorted(filenames):
            yield Path(dirpath) / fname
