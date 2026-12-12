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

"""Check the provider lifecycle and declared sparse support without a campaign."""

import numpy as np
from flepimop2.axis import Axis, AxisCollection
from flepimop2.parameter.abc import ParameterRequest

from flepimop2.parameter.sparse_table import SparseTableEntry, SparseTableParameter
from flepimop2.system.op_system import OpSystemSystem

axes = AxisCollection({
    "group": Axis(name="group", kind="categorical", size=2, labels=("a", "b")),
})
system = OpSystemSystem(
    spec={
        "kind": "expr",
        "state": ["x"],
        "equations": {"x": "-rate*x"},
    }
)
assert set(system.requested_parameters(axes)) == {"rate"}  # ruff: ignore[assert] - known-answer example
state_specification = system.model_state(axes)
assert state_specification is not None  # ruff: ignore[assert] - known-answer example
assert state_specification.parameter_names == ()  # ruff: ignore[assert] - known-answer example
np.testing.assert_allclose(system.step(0.0, np.asarray([2.0]), rate=0.5), [-1.0])

table = SparseTableParameter(
    indices=("group", "group"),
    entries=[SparseTableEntry(index=("a", "b"), value=0.25)],
)
assert table.support(axes) == ((0, 1),)  # ruff: ignore[assert] - known-answer example
sample = table.sample(
    axes=axes, request=ParameterRequest(name="routing", axes=("group", "group"))
)
np.testing.assert_array_equal(sample.value, [[0, 0.25], [0, 0]])
edge = SparseTableParameter(
    indices=table.indices, entries=table.entries, edge_axis="edge"
)
declaration = edge.routing_declaration()
assert declaration == {  # ruff: ignore[assert] - known-answer example
    "indices": ("group", "group"),
    "edge_axis": "edge",
    "support": (("a", "b"),),
}
try:
    table.routing_declaration()
except ValueError:
    pass
else:
    message = "Dense mode must not publish an undeclared edge layout"
    raise AssertionError(message)
print(  # ruff: ignore[print] - visible example output
    "provider RHS=-1; sparse support=(0,1), value=0.25; dense edge declaration refused"
)
