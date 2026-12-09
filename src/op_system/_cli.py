"""Command-line access to bounded declared-transition diagrams."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from ._normalize import normalize_rhs
from .diagram import export_transition_diagram


def _load_spec(path: Path) -> Mapping[str, object]:
    """Read one raw RHS mapping, with optional safe YAML support.

    Returns:
        The raw specification mapping.

    Raises:
        ValueError: Input is invalid or optional YAML support is unavailable.
        ModuleNotFoundError: The optional YAML installation is broken.
    """
    text = path.read_text(encoding="utf-8")
    value: object
    if path.suffix.lower() == ".json":
        value = json.loads(text)
    elif path.suffix.lower() in {".yaml", ".yml"}:
        try:
            yaml = importlib.import_module("yaml")
        except ModuleNotFoundError as error:
            if error.name != "yaml":
                raise
            msg = 'YAML input requires: pip install "op-system[diagram]"'
            raise ValueError(msg) from error
        try:
            value = yaml.safe_load(text)
        except yaml.YAMLError as error:
            msg = f"Invalid YAML specification: {error}"
            raise ValueError(msg) from error
    else:
        msg = "Input must have a .json, .yaml or .yml extension"
        raise ValueError(msg)
    if not isinstance(value, Mapping) or not all(isinstance(key, str) for key in value):
        msg = "Input must be one raw RHS specification mapping with string keys"
        raise ValueError(msg)
    return value


def _write_dot(dot: str, path: Path | None) -> None:
    """Write validated DOT to standard output or an exclusively created file."""
    if path is None:
        sys.stdout.write(dot)
    else:
        with path.open("x", encoding="utf-8") as output:
            output.write(dot)


def main(argv: Sequence[str] | None = None) -> None:
    """Export a declared-transition DOT graph from a raw RHS input file.

    Output files are created exclusively, after complete normalization and graph
    validation. Existing files are never overwritten. Unexpected faults retain
    their traceback; expected input, unsupported-feature and I/O failures use
    argparse's nonzero exit status and standard error.
    """
    parser = argparse.ArgumentParser(prog="op-system")
    commands = parser.add_subparsers(dest="command", required=True)
    diagram = commands.add_parser(
        "diagram", help="export declared-transition Graphviz DOT"
    )
    diagram.add_argument("spec", type=Path, help="raw RHS .json/.yaml/.yml file")
    diagram.add_argument(
        "-o", "--output", type=Path, help="new DOT file; default: stdout"
    )
    diagram.add_argument("--max-states", type=int, default=1000)
    diagram.add_argument("--max-transitions", type=int, default=5000)
    args = parser.parse_args(argv)
    try:
        graph = export_transition_diagram(
            normalize_rhs(_load_spec(args.spec)),
            max_states=args.max_states,
            max_transitions=args.max_transitions,
        )
        _write_dot(graph.dot, args.output)
    except (OSError, ValueError, NotImplementedError) as error:
        parser.error(str(error))
