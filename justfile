run := "uv run"
provider_dir := "flepimop2-op_system"
provider_run := run + " --directory " + provider_dir

# Run all default tasks for local development
default: dev docs

# Run all default dev tasks
dev: ruff mypy test

# Run all default CI tasks
ci: quality test docs citation

# Validate CFF syntax in an isolated tool environment.
[group('ci')]
citation:
	uvx --from cffconvert==2.0.0 cffconvert --validate
	uv run scripts/citation_metadata.py

# Qualify the core compiler separately from provider tests.
[group('ci')]
qualify: qualify-numpy qualify-jax qualify-torch qualify-strict

# Optional suitable-CUDA-device qualification; CPU skips cannot pass this target.
[group('dev')]
qualify-cupy:
    uv sync --dev --extra cupy
    uv run --no-sync python scripts/qualify_backend.py cupy

[group('ci')]
qualify-numba:
    uv sync --dev --extra numba
    uv run --no-sync python scripts/qualify_backend.py numba

[group('ci')]
qualify-numpy:
	uv sync --dev
	uv run --no-sync python scripts/qualify_backend.py numpy

[group('ci')]
qualify-jax:
	uv sync --dev --extra jax
	uv run --no-sync python scripts/qualify_backend.py jax

[group('ci')]
qualify-torch:
	uv sync --dev
	uv pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
	uv run --no-sync python scripts/qualify_backend.py torch

# Larger serial CPU timings are opt-in; install desired backends first.
[group('dev')]
benchmark *args:
	uv run --no-sync python -m scripts.benchmark_hierarchical {{args}}

# Format code in both packages
[group('dev')]
fmt: fmt-root fmt-provider

# Run local Ruff formatting and lint fixes in both packages
[group('dev')]
ruff: fmt lint

# Run local lint fixes in both packages
[group('dev')]
lint: lint-root lint-provider

# Run CI Ruff checks in both packages
[group('ci')]
ci-ruff: ci-ruff-root ci-ruff-provider

# Format the root package
[group('dev')]
fmt-root:
	{{run}} ruff format

# Run Ruff lint fixes for the root package
[group('dev')]
lint-root:
	{{run}} ruff check --fix

# Run CI Ruff checks for the root package
[group('ci')]
ci-ruff-root:
	{{run}} ruff format --check
	{{run}} ruff check --no-fix

# Format the provider package
[group('dev')]
fmt-provider:
	{{provider_run}} ruff format

# Run Ruff lint fixes for the provider package
[group('dev')]
lint-provider:
	{{provider_run}} ruff check --fix

# Run CI Ruff checks for the provider package
[group('ci')]
ci-ruff-provider:
	{{provider_run}} ruff format --check
	{{provider_run}} ruff check --no-fix

# Run all tests in both packages
[group('dev')]
[group('ci')]
test: test-root test-provider

# Run the root package test suite
[group('dev')]
[group('ci')]
test-root:
	{{run}} pytest

# Run the provider package test suite
[group('dev')]
[group('ci')]
test-provider: provider-sync
	cd {{provider_dir}} && .venv/bin/python -m pytest

# Create/refresh the provider venv and install all deps (including dev group).
# Run this once before running provider pytest/mypy if you aren't using `ci`.
[group('dev')]
provider-sync:
	cd {{provider_dir}} && uv venv --clear
	cd {{provider_dir}} && uv sync --dev --reinstall-package op-system

# Run type checks in both packages
[group('dev')]
[group('ci')]
mypy: mypy-root mypy-provider

# Run mypy for the root package
[group('dev')]
[group('ci')]
mypy-root:
	{{run}} mypy

# Run mypy for the provider package
[group('dev')]
[group('ci')]
mypy-provider: provider-sync
	cd {{provider_dir}} && .venv/bin/python -m mypy --strict --namespace-packages --explicit-package-bases src/flepimop2

# Run all CI quality checks
[group('ci')]
quality: ci-ruff mypy

# Build core package artifacts and validate metadata
[group('ci')]
build-check-core:
	rm -rf dist
	{{run}} --with build --with twine python -m build
	{{run}} --with twine python -m twine check --strict dist/*
	{{run}} python scripts/validate_core_artifacts.py dist/*

# Build provider package artifacts and validate metadata
[group('ci')]
build-check-provider:
	cd {{provider_dir}} && rm -rf dist
	{{provider_run}} --with build --with twine python -m build --wheel
	cd {{provider_dir}} && uv run --with twine python -m twine check --strict dist/*

[group('ci')]
build-check: build-check-core build-check-provider

# Install built core package into a clean environment and run tests against the wheel
[group('ci')]
build-test-core:
	#!/usr/bin/env bash
	set -euo pipefail
	CLEANROOM="$(mktemp -d)"
	trap 'rm -rf "${CLEANROOM}"' EXIT
	uv export --frozen --only-group dev --no-emit-project --format requirements.txt --no-hashes --output-file "${CLEANROOM}/dev-requirements.txt" >/dev/null
	{{run}} --with build python -m build --wheel --outdir "${CLEANROOM}/dist"
	uv venv --python "${UV_PYTHON_VERSION:-3.12}" "${CLEANROOM}/venv"
	uv pip install --python "${CLEANROOM}/venv/bin/python" "${CLEANROOM}/dist"/*.whl
	uv pip install --python "${CLEANROOM}/venv/bin/python" -r "${CLEANROOM}/dev-requirements.txt"
	cp pyproject.toml "${CLEANROOM}/pyproject.toml"
	cp README.md "${CLEANROOM}/README.md"
	cp -R tests "${CLEANROOM}/tests"
	cp -R scripts "${CLEANROOM}/scripts"
	cp -R benchmarks "${CLEANROOM}/benchmarks"
	cp -R examples "${CLEANROOM}/examples"
	mkdir -p "${CLEANROOM}/.github/workflows"
	cp .github/workflows/gh-pages.yaml .github/workflows/release.yaml "${CLEANROOM}/.github/workflows/"
	mkdir -p "${CLEANROOM}/docs/guides"
	cp docs/guides/getting-started.md "${CLEANROOM}/docs/guides/getting-started.md"
	cp docs/guides/dependency-structure.md "${CLEANROOM}/docs/guides/dependency-structure.md"
	cp docs/guides/native-actions.md "${CLEANROOM}/docs/guides/native-actions.md"
	cp docs/guides/latex-export.md "${CLEANROOM}/docs/guides/latex-export.md"
	cp docs/guides/latent-observables.md "${CLEANROOM}/docs/guides/latent-observables.md"
	cp docs/guides/impulses.md "${CLEANROOM}/docs/guides/impulses.md"
	cp docs/guides/*.md "${CLEANROOM}/docs/guides/"
	cd "${CLEANROOM}"
	"${CLEANROOM}/venv/bin/pytest" --import-mode=importlib tests --quiet --exitfirst

# Install built provider package into a clean environment and run provider tests against the wheel
[group('ci')]
build-test-provider:
	#!/usr/bin/env bash
	set -euo pipefail
	CLEANROOM="$(mktemp -d)"
	trap 'rm -rf "${CLEANROOM}"' EXIT
	cd {{provider_dir}}
	uv export --frozen --only-group dev --no-emit-project --format requirements.txt --no-hashes --output-file "${CLEANROOM}/dev-requirements.txt" >/dev/null
	uv run --with build python -m build --wheel --outdir "${CLEANROOM}/provider-dist"
	cd ..
	{{run}} --with build python -m build --wheel --outdir "${CLEANROOM}/core-dist"
	uv venv --python "${UV_PYTHON_VERSION:-3.12}" "${CLEANROOM}/venv"
	uv pip install --python "${CLEANROOM}/venv/bin/python" --resolution lowest-direct --find-links "${CLEANROOM}/core-dist" "${CLEANROOM}/provider-dist"/*.whl
	uv pip install --python "${CLEANROOM}/venv/bin/python" -r "${CLEANROOM}/dev-requirements.txt"
	cp {{provider_dir}}/pyproject.toml "${CLEANROOM}/pyproject.toml"
	cp -R {{provider_dir}}/src "${CLEANROOM}/src"
	cp -R {{provider_dir}}/tests "${CLEANROOM}/tests"
	cp -R {{provider_dir}}/examples "${CLEANROOM}/examples"
	cp scripts/qualify_provider_types.py "${CLEANROOM}/qualify_provider_types.py"
	cd "${CLEANROOM}"
	export PATH="${CLEANROOM}/venv/bin:${PATH}"
	"${CLEANROOM}/venv/bin/pytest" --import-mode=importlib tests --quiet --exitfirst
	"${CLEANROOM}/venv/bin/python" qualify_provider_types.py

[group('ci')]
build-test: build-test-core build-test-provider

[group('ci')]
build-all-core: build-check-core build-test-core

[group('ci')]
build-all-provider: build-check-provider build-test-provider

[group('ci')]
build-all: build-all-core build-all-provider

release-check-core:
	{{run}} python scripts/release_validate.py --scope core

release-validate-core: citation release-check-core build-all-core

release-check: release-check-core

release-validate: release-validate-core

# Build API reference for the documentation using `mkdocstrings`
[group('docs')]
api-reference:
	{{run}} scripts/api-reference.py

# Build the documentation using `mkdocs`
[group('docs')]
docs: api-reference figures-check
	{{run}} mkdocs build --verbose --strict
	{{run}} python scripts/check_api_reference.py

# Verify generated vignette inputs and export identity; no plotting dependency.
figures-check:
	{{run}} python examples/illustrate_reactions.py --check
	{{run}} python examples/illustrate_named_kernels.py --check
	{{run}} python examples/illustrate_static_routing.py --check

# Serve the documentation locally using `mkdocs`
[group('docs')]
serve: api-reference
	{{run}} mkdocs serve

# Clean generated venvs, lockfiles, caches, and built docs
[group('dev')]
[unix]
clean:
	rm -rf dist
	rm -rf site
	rm -f uv.lock
	rm -rf .venv
	rm -rf .*_cache
	rm -rf flepimop2-op_system/dist
	rm -f flepimop2-op_system/uv.lock
	rm -rf flepimop2-op_system/.venv
	rm -rf flepimop2-op_system/.*_cache

# Fast public docstrings and checked documentation, without provider setup.
doctest:
	uv run pytest --doctest-modules src/op_system tests/op_system/test_documentation.py tests/op_system/test_model_guide.py

example-reactions:
	uv run python examples/independent_reactions.py

# Optional real external-runtime expression check; no skipped or downloaded Julia.
qualify-julia executable="julia":
	uv run --no-sync python examples/portable_julia.py --julia {{quote(executable)}}

# CPU standard-conformance slice; strict is only a test dependency.
qualify-strict:
	uv sync --dev --group strict
	uv run --no-sync python scripts/qualify_backend.py strict
