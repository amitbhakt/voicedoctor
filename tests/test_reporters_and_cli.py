"""Exhaustive tests for HUD reporters and Typer CLI."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

from rich.console import Console
from typer.testing import CliRunner

from voicedoctor import __version__
from voicedoctor.cli import app
from voicedoctor.hud import JsonReporter, MarkdownReporter, TerminalHudReporter
from voicedoctor.scanner import ProjectScanner


def test_reporters_clean_and_populated(tmp_path: Path) -> None:
    clean_file = tmp_path / "clean.py"
    clean_file.write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "stt = DeepgramSTTService(api_key='x', interim_results=True)\n",
        encoding="utf-8",
    )
    clean_report = ProjectScanner().scan(clean_file)
    buf = StringIO()
    TerminalHudReporter(console=Console(file=buf, force_terminal=False, width=100)).render(clean_report)
    assert "100/100" in buf.getvalue()
    assert "No configuration issues detected." in buf.getvalue()
    assert "No configuration issues detected." in MarkdownReporter().format(clean_report)

    bad_file = tmp_path / "bad.py"
    bad_file.write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "stt = DeepgramSTTService(api_key='x', interim_results=False)\n",
        encoding="utf-8",
    )
    bad_report = ProjectScanner().scan(tmp_path)
    buf2 = StringIO()
    TerminalHudReporter(console=Console(file=buf2, force_terminal=False, width=100)).render(bad_report)
    rendered = buf2.getvalue()
    assert "STT_INTERIM_DISABLED" in rendered
    assert "bad.py:2" in rendered
    assert "+300 to +700 ms" in rendered

    parsed_json = json.loads(JsonReporter().format(bad_report))
    assert parsed_json["score"] == 82


def test_cli_end_to_end_flags_and_exit_codes(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_sample.py").write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "stt = DeepgramSTTService(api_key='x', interim_results=False)\n",
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "from pipecat.services.deepgram.stt import DeepgramSTTService\n"
        "stt = DeepgramSTTService(api_key='x', interim_results=True)\n",
        encoding="utf-8",
    )

    runner = CliRunner()

    # Default excludes tests/
    res_default = runner.invoke(app, ["scan", str(tmp_path), "--format", "json", "--strict"])
    assert res_default.exit_code == 0
    assert json.loads(res_default.stdout)["files_scanned"] == 1

    # --include-tests includes tests/
    res_inc = runner.invoke(
        app, ["scan", str(tmp_path), "--include-tests", "--format", "json", "--strict"]
    )
    assert res_inc.exit_code == 1
    assert json.loads(res_inc.stdout)["files_scanned"] == 2

    # Markdown output
    res_md = runner.invoke(app, ["scan", str(tmp_path), "--include-tests", "--format", "md"])
    assert res_md.exit_code == 0
    assert "# voicedoctor Settings Health Report" in res_md.stdout

    # Terminal output
    res_term = runner.invoke(app, ["scan", str(tmp_path)])
    assert res_term.exit_code == 0
    assert "Settings Health HUD" in res_term.stdout

    # Missing target path returns exit code 2
    res_missing = runner.invoke(app, ["scan", str(tmp_path / "nope")])
    assert res_missing.exit_code == 2

    # Version command
    res_ver = runner.invoke(app, ["version"])
    assert res_ver.exit_code == 0
    assert __version__ in res_ver.stdout
