"""Compare explicit routing edges with independent linear trajectories.

Run ``uv run python examples/static_sparse_routing.py``. This manufactured
three-state transfer checks storage, equations and trajectories. It makes no
throughput claim: the compiler currently uses coordinate masks and reductions.
"""

import copy

import numpy as np

from op_system import compile_spec

SUPPORT = [["a", "b"], ["b", "c"], ["c", "a"]]
SPEC = {
    "kind": "transitions",
    "axes": [{"name": "imm", "coords": ["a", "b", "c"]}],
    "state": ["X[imm]"],
    "transitions": [{"from": "X[imm:i]", "to": "X[imm:j]", "rate": "K[imm:i,imm:j]"}],
    "sparse_routing": {
        "K": {"indices": ["imm", "imm"], "edge_axis": "edge", "support": SUPPORT}
    },
}
sparse = compile_spec(SPEC)
dense_spec = copy.deepcopy(SPEC)
del dense_spec["sparse_routing"]
dense = compile_spec(dense_spec)
weights = np.array([0.2, 0.3, 0.1])
matrix = np.array([[0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.1, 0.0, 0.0]])
generator = matrix.T - np.diag(matrix.sum(axis=1))
initial = np.array([0.8, 0.1, 0.1])
times = np.linspace(0.0, 10.0, 21)
eigenvalues, eigenvectors = np.linalg.eig(generator)
coefficients = np.linalg.solve(eigenvectors, initial)
reference = np.stack(
    [
        np.real_if_close(eigenvectors @ (np.exp(eigenvalues * t) * coefficients))
        for t in times
    ],
    axis=1,
)
for model, parameter in [(sparse, weights), (dense, matrix)]:
    np.testing.assert_allclose(
        model.eval_fn(0, initial, K=parameter), generator @ initial
    )
    state = initial.copy()
    trajectory = [state.copy()]
    step = 0.005
    for index in range(2000):
        t = index * step
        k1 = model.eval_fn(t, state, K=parameter)
        k2 = model.eval_fn(t + step / 2, state + step * k1 / 2, K=parameter)
        k3 = model.eval_fn(t + step / 2, state + step * k2 / 2, K=parameter)
        k4 = model.eval_fn(t + step, state + step * k3, K=parameter)
        state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if (index + 1) % 100 == 0:
            trajectory.append(state.copy())
    actual = np.stack(trajectory, axis=1)
    np.testing.assert_allclose(actual, reference, rtol=1e-10, atol=2e-12)
    np.testing.assert_allclose(actual.sum(axis=0), 1.0, atol=2e-14)

print("Edge storage and independent trajectory control passed.")  # ruff: ignore[print]
