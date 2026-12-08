"""Check provider-only artifact and publication permission boundaries."""

from pathlib import Path

import yaml  # type: ignore[import-untyped]


def test_provider_publication_is_separate_and_guarded() -> None:
    """Provider publication requires OIDC and production default-head checks."""
    workflow = yaml.safe_load(
        Path(".github/workflows/release-provider.yaml").read_text(encoding="utf-8")
    )
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert jobs["publish-provider"]["permissions"] == {"id-token": "write"}
    steps = jobs["validate"]["steps"]
    guard = next(
        step for step in steps if step["name"].startswith("Require authoritative")
    )
    assert "inputs.publish-target == 'pypi'" in guard["if"]
    assert "inputs.create-github-release" in guard["if"]
    assert "GITHUB_REF_NAME" in guard["run"]
    assert "DEFAULT_BRANCH" in guard["run"]
    assert "git rev-parse HEAD" in guard["run"]
    build = next(
        step for step in steps if step["name"] == "Build provider release artifacts"
    )
    assert "cd flepimop2-op_system" in build["run"]
    upload = next(
        step for step in steps if step["name"] == "Upload provider package artifacts"
    )
    assert upload["with"]["path"] == "release-dist/flepimop2_op_system/*"
    assert "deploy-docs" not in workflow["on"]["workflow_dispatch"]["inputs"]
    assert jobs["create-github-release"]["needs"] == ["validate", "publish-provider"]
