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

"""Run a declared NumPy provider campaign and retain independent controls.

Provider example under GPL-3.0-or-later, like its containing distribution.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from flepimop2.axis import AxisCollection, ResolvedShape
from flepimop2.engine.abc import build as build_engine
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.abc import build as build_system


def main(config_path: Path, directory: Path) -> None:
    """Resolve installed providers, inspect requests, bind and execute one run.

    Raises:
        ValueError: The supplied parameter names differ from requested names.
    """
    directory.mkdir(parents=True, exist_ok=False)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes)
    system = build_system(config["system"])
    engine = build_engine(config["engine"])
    axes = AxisCollection()
    requests = system.requested_parameters(axes)
    if set(requests) != set(config["parameters"]):
        msg = "Campaign values must match the complete parameter requests"
        raise ValueError(msg)
    parameters = {
        name: ParameterValue(np.asarray(value, dtype=np.float64), ResolvedShape())
        for name, value in config["parameters"].items()
    }
    receipt = {
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "configuration_sha256": sha256(config_bytes).hexdigest(),
        "versions": {
            name: version(name)
            for name in (
                "numpy",
                "flepimop2",
                "op-system",
                "op-engine",
                "flepimop2-op-system",
                "flepimop2-op-engine",
            )
        },
        "requests": {
            name: {"axes": list(request.axes), "broadcast": request.broadcast}
            for name, request in requests.items()
        },
        "system_type": type(system).__module__,
        "engine_type": type(engine).__module__,
        "scope": "scalar NumPy CPU float64 transfer; no native Torch/broker claim",
    }
    (directory / "plan.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (directory / "configuration.yaml").write_bytes(config_bytes)
    state = np.array([10.0, 0.0])
    bound = system.bind({"rate": np.asarray(0.7)})
    np.testing.assert_allclose(bound(np.float64(0), state), [-7.0, 7.0])
    times = np.asarray(config["times"], dtype=np.float64)
    result = engine.run(
        system, times, {}, parameters, model_state=system.model_state(axes)
    )
    np.save(directory / "trajectory.npy", result)
    expected_remaining = 10 * np.exp(-0.7 * times)
    expected = np.column_stack((times, expected_remaining, 10 - expected_remaining))
    np.testing.assert_allclose(result, expected, rtol=2e-8, atol=2e-8)
    np.testing.assert_allclose(np.asarray(result)[:, 1:].sum(axis=1), 10, atol=1e-12)
    (directory / "control.json").write_text(
        json.dumps(
            {
                "passed": True,
                "maximum_absolute_error": float(np.max(np.abs(result - expected))),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configuration", type=Path)
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    main(arguments.configuration, arguments.directory)
