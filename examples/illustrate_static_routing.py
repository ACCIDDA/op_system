"""Illustrate ordered routing buffers and independently checked transfer paths.

Render with optional Matplotlib; --check requires only the core dependencies.
"""

from __future__ import annotations

import argparse
import copy
import importlib
from pathlib import Path

import numpy as np
from illustration_artifacts import IllustrationData, build_artifacts

from op_system import compile_spec


def _control() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    support = [["a", "b"], ["b", "c"], ["c", "a"]]
    spec = {
        "kind": "transitions",
        "axes": [{"name": "imm", "coords": ["a", "b", "c"]}],
        "state": ["X[imm]"],
        "transitions": [
            {"from": "X[imm:i]", "to": "X[imm:j]", "rate": "K[imm:i,imm:j]"}
        ],
        "sparse_routing": {
            "K": {"indices": ["imm", "imm"], "edge_axis": "edge", "support": support}
        },
    }
    edge = np.asarray([0.2, 0.3, 0.1])
    matrix = np.asarray([[0, 0.2, 0], [0, 0, 0.3], [0.1, 0, 0]])
    generator = matrix.T - np.diag(matrix.sum(axis=1))
    initial = np.asarray([0.8, 0.1, 0.1])
    dense_spec = copy.deepcopy(spec)
    del dense_spec["sparse_routing"]
    sparse, dense = compile_spec(spec), compile_spec(dense_spec)
    # Each basis state probes a column of the independent linear generator.
    for basis in np.eye(3):
        np.testing.assert_allclose(sparse.eval_fn(0, basis, K=edge), generator @ basis)
        np.testing.assert_allclose(dense.eval_fn(0, basis, K=matrix), generator @ basis)
    times = np.linspace(0.0, 10.0, 101)
    eigenvalues, eigenvectors = np.linalg.eig(generator)
    coefficients = np.linalg.solve(eigenvectors, initial)
    reference = np.asarray(
        [
            np.real_if_close(eigenvectors @ (np.exp(eigenvalues * t) * coefficients))
            for t in times
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(reference.sum(axis=1), 1.0, atol=2e-14)
    # Refined Euler checks the plotted eigendecomposition independently.
    state = initial.copy()
    for index in range(20000):
        state += 0.0005 * sparse.eval_fn(index * 0.0005, state, K=edge)
    np.testing.assert_allclose(state, reference[-1], atol=2e-5, rtol=0)
    return times, reference, matrix, initial


def _render(
    output: Path, times: np.ndarray, trajectory: np.ndarray, matrix: np.ndarray
) -> None:
    mpl = importlib.import_module("matplotlib")
    mpl.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    plt.rcParams.update({"svg.hashsalt": "static-routing", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    axes[0].imshow(matrix, cmap="Blues", vmin=0, vmax=0.3)
    edge_labels = {(0, 1): "e0", (1, 2): "e1", (2, 0): "e2"}
    for row, column in np.ndindex(matrix.shape):
        label = edge_labels.get((row, column))
        axes[0].text(
            column,
            row,
            f"{label}\n{matrix[row, column]:g}" if label else "0",
            ha="center",
            va="center",
            color="white" if matrix[row, column] >= 0.2 else "#243746",
        )
    axes[0].set(
        xticks=range(3),
        xticklabels=list("abc"),
        yticks=range(3),
        yticklabels=list("abc"),
        xlabel="Target coordinate",
        ylabel="Source coordinate",
        title="Dense values and ordered edge labels",
    )
    for index, (color, marker) in enumerate(
        zip(("#0072B2", "#D55E00", "#009E73"), ("o", "s", "^"), strict=True)
    ):
        axes[1].plot(
            times,
            trajectory[:, index],
            color=color,
            marker=marker,
            markevery=20,
            label=f"X[{list('abc')[index]}]",
        )
    axes[1].set(
        xlabel="Time (arbitrary units)",
        ylabel="Population fraction",
        title="Independent linear-system solution",
        ylim=(0, 0.85),
    )
    axes[1].legend(frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "figure.svg", metadata={"Date": None})
    svg = output / "figure.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    fig.savefig(output / "figure.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    """Render or verify the source-bound manufactured routing illustration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/assets/static-routing",
    )
    args = parser.parse_args()
    times, trajectory, matrix, initial = _control()
    # Figure precision only; _control checks full-precision equations and paths.
    times, trajectory = np.round(times, 9), np.round(trajectory, 9)
    table = (
        "| Edge buffer | Source → target | Value | Initial flux |\n"
        "| --- | --- | ---: | ---: |\n"
    )
    for index, (source, target) in enumerate(((0, 1), (1, 2), (2, 0))):
        table += (
            f"| e{index} | {list('abc')[source]} → {list('abc')[target]} | "
            f"{matrix[source, target]:g} | "
            f"{matrix[source, target] * initial[source]:g} |\n"
        )
    build_artifacts(
        args.output,
        IllustrationData(
            table,
            {
                "times": times.tolist(),
                "trajectory": trajectory.tolist(),
                "matrix": matrix.tolist(),
                "initial": initial.tolist(),
            },
        ),
        [Path(__file__)],
        lambda output: _render(output, times, trajectory, matrix),
        check=args.check,
    )


if __name__ == "__main__":
    main()
