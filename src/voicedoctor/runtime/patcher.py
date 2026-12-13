"""Zero-code runtime import hook & subprocess runner for `voicedoctor run`."""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import os
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

from voicedoctor.runtime.livekit_doctor import LiveKitDoctor

_PATCHED_ATTR = "_voicedoctor_patched"


def patch_livekit_session_class(session_cls: type[Any], export_dir: str | Path = ".voicedoctor/runs") -> None:
    """Wrap `AgentSession.__init__` idempotently so every session attaches LiveKitDoctor."""
    if getattr(session_cls, _PATCHED_ATTR, False):
        return

    orig_init = session_cls.__init__

    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        if not getattr(self, "_voicedoctor_attached", False):
            LiveKitDoctor.attach(self, export_dir=export_dir, auto_print=True)
            setattr(self, "_voicedoctor_attached", True)

    session_cls.__init__ = _wrapped_init  # type: ignore[method-assign]
    setattr(session_cls, _PATCHED_ATTR, True)


class _LiveKitImportFinder(importlib.abc.MetaPathFinder):
    """Patches `livekit.agents.AgentSession` as soon as `livekit.agents` is imported."""

    def __init__(self, export_dir: str | Path = ".voicedoctor/runs") -> None:
        self._export_dir = export_dir
        self._in_hook = False

    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if self._in_hook or fullname != "livekit.agents":
            return None

        self._in_hook = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._in_hook = False

        if spec is None or spec.loader is None:
            return None

        orig_exec = spec.loader.exec_module

        def _wrapped_exec(module: Any) -> None:
            orig_exec(module)
            session_cls = getattr(module, "AgentSession", None)
            if isinstance(session_cls, type):
                patch_livekit_session_class(session_cls, export_dir=self._export_dir)

        spec.loader.exec_module = _wrapped_exec  # type: ignore[method-assign]
        return spec


class RuntimePatcher:
    """Installs zero-code runtime hooks for LiveKit Agents."""

    @staticmethod
    def install(export_dir: str | Path = ".voicedoctor/runs") -> None:
        """Install hook immediately if imported, or on first import of `livekit.agents`."""
        existing = sys.modules.get("livekit.agents")
        if existing is not None:
            session_cls = getattr(existing, "AgentSession", None)
            if isinstance(session_cls, type):
                patch_livekit_session_class(session_cls, export_dir=export_dir)

        existing_finder = next(
            (f for f in sys.meta_path if isinstance(f, _LiveKitImportFinder)),
            None,
        )
        if existing_finder is not None:
            existing_finder._export_dir = export_dir
        else:
            sys.meta_path.insert(0, _LiveKitImportFinder(export_dir=export_dir))

    @staticmethod
    def resolve_python_executable(explicit_python: str | None = None, cwd: Path | None = None) -> str:
        """Pick the target project's Python virtualenv when available."""
        if explicit_python:
            return explicit_python
        search_roots = [cwd] if cwd is not None else []
        if Path.cwd() not in search_roots:
            search_roots.append(Path.cwd())
        for root in search_roots:
            for venv_name in (".venv", "venv"):
                cand = root / venv_name / "bin" / "python"
                if cand.exists():
                    return str(cand)
        active_venv = os.environ.get("VIRTUAL_ENV")
        if active_venv:
            cand = Path(active_venv) / "bin" / "python"
            if cand.exists():
                return str(cand)
        return sys.executable

    @classmethod
    def run_script(
        cls,
        script_path: Path,
        script_args: list[str],
        *,
        python_executable: str | None = None,
        export_dir: str | Path = ".voicedoctor/runs",
    ) -> int:
        """Execute a Voice AI Python script with RuntimePatcher active inside its own venv."""
        resolved_script = script_path.expanduser().resolve()
        if not resolved_script.exists():
            raise FileNotFoundError(f"Script not found: {resolved_script}")

        target_python = cls.resolve_python_executable(python_executable, cwd=resolved_script.parent)
        voicedoctor_src = str(Path(__file__).resolve().parents[2])

        env = os.environ.copy()
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{voicedoctor_src}{os.pathsep}{existing_pp}" if existing_pp else voicedoctor_src
        )
        env["VOICEDOCTOR_EXPORT_DIR"] = str(export_dir)

        bootstrap = (
            "import os, runpy, sys; "
            "from voicedoctor.runtime.patcher import RuntimePatcher; "
            "RuntimePatcher.install(export_dir=os.environ.get('VOICEDOCTOR_EXPORT_DIR', '.voicedoctor/runs')); "
            "sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')"
        )
        proc = subprocess.run(
            [target_python, "-c", bootstrap, str(resolved_script), *script_args],
            env=env,
        )
        return proc.returncode


def run_module_in_process(script_path: Path, script_args: list[str], export_dir: str | Path) -> None:
    """Helper for testing in-process patched execution."""
    RuntimePatcher.install(export_dir=export_dir)
    old_argv = sys.argv[:]
    sys.argv = [str(script_path), *script_args]
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        sys.argv = old_argv
