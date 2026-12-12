# flepimop2-op_system: Operator-Partitioned System Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Execute the literal provider reference source and inventory owned interfaces."""

import ast
import importlib
import inspect
import json
import runpy
from pathlib import Path


def test_provider_owned_public_surface() -> None:
    """New provider exports, fields and owned overrides require an example map."""
    rows = json.loads(Path(__file__).with_name("api_inventory.json").read_text())
    for module_name in (
        "flepimop2.system.op_system",
        "flepimop2.parameter.sparse_table",
    ):
        module = importlib.import_module(module_name)
        entries = [
            row for row in rows if row["import"].rsplit(".", 1)[0] == module_name
        ]
        assert {row["import"].rsplit(".", 1)[1] for row in entries} == set(
            module.__all__
        )
        for row in entries:
            obj = getattr(module, row["import"].rsplit(".", 1)[1])
            if not inspect.isclass(obj):
                continue
            tree = ast.parse(inspect.getsource(obj))
            declaration = next(
                node for node in tree.body if isinstance(node, ast.ClassDef)
            )
            fields = [
                node.target.id
                for node in declaration.body
                if isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and not node.target.id.startswith("_")
            ]
            methods = [
                node.name
                for node in declaration.body
                if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
            ]
            assert fields == row["fields"]
            assert methods == row["owned_methods"]


def test_provider_reference_companion() -> None:
    """The same file embedded in the reference checks lifecycle and sparse values."""
    root = Path(__file__).resolve().parents[1]
    runpy.run_path(str(root / "examples/public_api.py"))
