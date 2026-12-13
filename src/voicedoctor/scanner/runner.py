"""ProjectScanner orchestrating adapters, env scanning, rules, and grading."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from voicedoctor import __version__
from voicedoctor.scanner.adapters import (
    BaseFrameworkAdapter,
    GenericSDKAdapter,
    LiveKitAdapter,
    PipecatAdapter,
)
from voicedoctor.scanner.ast_utils import (
    extract_calls,
    find_blocking_calls_in_async,
    parse_python_file,
)
from voicedoctor.scanner.config_scanner import ConfigFileScanner
from voicedoctor.scanner.env_scanner import EnvScanner
from voicedoctor.scanner.models import AsyncAntiPattern, NormalizedProject
from voicedoctor.scanner.rules import HealthGrader, RuleRegistry
from voicedoctor.schema import ScanReport, Severity

_SKIP_DIRS = frozenset(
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
        "dist",
        "build",
        ".tox",
        "site-packages",
    }
)


class ProjectScanner:
    """Scans a Voice AI repository or file and emits a ScanReport."""

    def __init__(
        self,
        adapters: Sequence[BaseFrameworkAdapter] | None = None,
        registry: RuleRegistry | None = None,
        grader: HealthGrader | None = None,
        env_scanner: EnvScanner | None = None,
        config_scanner: ConfigFileScanner | None = None,
    ) -> None:
        self._adapters = tuple(
            adapters
            if adapters is not None
            else (PipecatAdapter(), LiveKitAdapter(), GenericSDKAdapter())
        )
        self._registry = registry or RuleRegistry()
        self._grader = grader or HealthGrader()
        self._env_scanner = env_scanner or EnvScanner()
        self._config_scanner = config_scanner or ConfigFileScanner()

    def extract_project(
        self,
        target: str | Path,
        *,
        include_tests: bool = False,
    ) -> NormalizedProject:
        """Extract normalized static + env configuration without running rules."""
        root = Path(target).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Target path does not exist: {root}")

        env_root = root.parent if root.is_file() else root
        project = NormalizedProject(target_path=str(root))
        project.env = self._env_scanner.scan(env_root)
        project.providers_detected.update(project.env.providers_detected)
        self._config_scanner.scan(root, project)

        py_files = self._iter_python_files(root, include_tests=include_tests)
        project.files_scanned = len(py_files) + len(project.config_files)

        for py_path in py_files:
            self._scan_python_file(py_path, project)
        return project

    def scan(self, target: str | Path, *, include_tests: bool = False) -> ScanReport:
        project = self.extract_project(target, include_tests=include_tests)

        findings = self._registry.evaluate(project)
        score = self._grader.score(findings)

        summary_counts = {
            Severity.CRITICAL.value: sum(1 for f in findings if f.severity == Severity.CRITICAL),
            Severity.WARNING.value: sum(1 for f in findings if f.severity == Severity.WARNING),
            Severity.INFO.value: sum(1 for f in findings if f.severity == Severity.INFO),
        }

        return ScanReport(
            tool_version=__version__,
            target_path=project.target_path,
            files_scanned=project.files_scanned,
            frameworks_detected=sorted(project.frameworks_detected, key=lambda f: f.value),
            providers_detected=sorted(p for p in project.providers_detected if p != "unknown"),
            score=score,
            findings=findings,
            summary_counts=summary_counts,
        )

    def _iter_python_files(self, root: Path, include_tests: bool = False) -> list[Path]:
        if root.is_file():
            return [root] if root.suffix == ".py" else []

        vendored_pipecat = root / "pipecat"
        skip_vendored_pipecat = (vendored_pipecat / "src" / "pipecat").is_dir()

        files: list[Path] = []
        for path in sorted(root.rglob("*.py")):
            parts = set(path.parts)
            if parts & _SKIP_DIRS:
                continue
            if skip_vendored_pipecat and path.is_relative_to(vendored_pipecat):
                continue
            if not include_tests and ("tests" in parts or path.name.startswith("test_")):
                continue
            files.append(path)
        return files

    def _scan_python_file(self, py_path: Path, project: NormalizedProject) -> None:
        try:
            source = py_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return

        parsed = parse_python_file(str(py_path), source)
        if parsed is None:
            return

        matched = [adapter for adapter in self._adapters if adapter.matches(parsed)]
        if not matched:
            return

        calls = extract_calls(parsed)
        for adapter in matched:
            adapter.extract(parsed, calls, project)

        for kind, call_name, fn_name, loc in find_blocking_calls_in_async(parsed):
            project.async_antipatterns.append(
                AsyncAntiPattern(
                    kind=kind,
                    call_name=call_name,
                    function_name=fn_name,
                    location=loc,
                )
            )


def scan_path(target: str | Path, *, include_tests: bool = False) -> ScanReport:
    """Convenience facade running ProjectScanner().scan(target)."""
    return ProjectScanner().scan(target, include_tests=include_tests)
