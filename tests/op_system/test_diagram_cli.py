"""End-to-end command-line diagram contracts and refusal preservation."""

from __future__ import annotations

import json
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- exercise actual CLI
import sys
from pathlib import Path

import pytest

SPEC = {
    "kind": "transitions",
    "state": ["S", "I", "R"],
    "transitions": [
        {"from": "S", "to": "I", "rate": "beta"},
        {"from": "I", "to": "R", "rate": "gamma"},
    ],
}


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the installed interpreter's module entry point.

    Returns:
        Captured process output, including expected failures.
    """
    return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [sys.executable, "-m", "op_system", "diagram", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_json_stdout_and_exclusive_file(tmp_path: Path) -> None:
    """Known SIR edges appear, stdout stays clean, existing files survive."""
    source = tmp_path / "model.json"
    source.write_text(json.dumps(SPEC), encoding="utf-8")
    result = _run(str(source))
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    assert result.stdout.startswith("digraph compartment_flows {")
    assert 'n0 -> n1 [label="beta"]' in result.stdout
    assert 'n1 -> n2 [label="gamma"]' in result.stdout
    target = tmp_path / "model.dot"
    created = _run(str(source), "-o", str(target))
    assert created.returncode == 0, created.stderr
    assert not created.stdout
    assert target.read_text(encoding="utf-8") == result.stdout
    target.write_text("retained evidence", encoding="utf-8")
    refused = _run(str(source), "-o", str(target))
    assert refused.returncode == 2
    assert not refused.stdout
    assert target.read_text(encoding="utf-8") == "retained evidence"
    original = source.read_bytes()
    assert _run(str(source), "-o", str(source)).returncode == 2
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("suffix", "text"),
    [
        (".json", "{"),
        (".json", "[]"),
        (".txt", "{}"),
        (".yaml", "!!python/object/apply:os.system ['false']"),
        (".yaml", "kind: ["),
        (".json", json.dumps({"kind": "expr", "state": ["S"], "expr": {"S": "0"}})),
    ],
)
def test_invalid_or_unsupported_input_never_creates_output(
    tmp_path: Path, suffix: str, text: str
) -> None:
    """Parse and exporter refusals precede output creation, including unsafe YAML."""
    source = tmp_path / ("invalid" + suffix)
    source.write_text(text, encoding="utf-8")
    target = tmp_path / "absent.dot"
    result = _run(str(source), "-o", str(target))
    assert result.returncode == 2
    assert not result.stdout
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr
    assert not target.exists()


def test_safe_yaml_and_bounds(tmp_path: Path) -> None:
    """YAML and JSON describe the same known graph; graph limits still refuse."""
    source = tmp_path / "model.yaml"
    source.write_text(
        "kind: transitions\nstate: [S, I]\n"
        "transitions:\n  - {from: S, to: I, rate: beta}\n",
        encoding="utf-8",
    )
    result = _run(str(source))
    assert result.returncode == 0, result.stderr
    assert 'n0 -> n1 [label="beta"]' in result.stdout
    limited = _run(str(source), "--max-states", "1")
    assert limited.returncode == 2
    assert not limited.stdout
    assert "size limit" in limited.stderr
    invalid = _run(str(source), "--max-transitions", "0")
    assert invalid.returncode == 2


def test_optional_yaml_absent_is_actionable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Missing optional YAML support gives an install instruction, while JSON works."""
    from op_system._cli import main  # ruff: ignore[import-outside-top-level]

    source = tmp_path / "model.yaml"
    source.write_text("kind: transitions\n", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "yaml", None)
    with pytest.raises(SystemExit) as error:
        main(["diagram", str(source)])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert 'pip install "op-system[diagram]"' in captured.err
    source = tmp_path / "model.json"
    source.write_text(json.dumps(SPEC), encoding="utf-8")
    main(["diagram", str(source)])
    assert "digraph compartment_flows" in capsys.readouterr().out


def test_installed_console_entrypoint(tmp_path: Path) -> None:
    """The package's generated console script exposes the same usable command."""
    source = tmp_path / "model.json"
    source.write_text(json.dumps(SPEC), encoding="utf-8")
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        [str(Path(sys.executable).with_name("op-system")), "diagram", str(source)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert 'n0 -> n1 [label="beta"]' in result.stdout
