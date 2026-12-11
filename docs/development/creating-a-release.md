# Creating a core release

This workflow releases only the independent MIT-licensed `op_system` core.
The default `release-scope=core` cannot build or publish `flepimop2-op-system`. The provider has a separate
version, changelog and release lifecycle; provider releases use the shared `release.yaml` workflow with `release-scope=provider` and
a namespaced `flepimop2-op_system-v<version>` tag.

## Prerequisites

- You have write access to
  [`ACCIDDA/op_system`](https://github.com/ACCIDDA/op_system).
- The core version in `pyproject.toml` is a canonical PEP 440 release version.
- `CITATION.cff` has the matching core version, release date, MIT license and
  `v<version>` artifact URL.
- `CHANGELOG.md` has a dated section for the core version.
- The release commit is the current default-branch head.
- Independent review approved that exact commit and required CI is green.

The provider version does not need to match the core. Core release validation
deliberately ignores it, while provider validation requires a matching version
and exact core dependency.

## 1. Run the local preflight

```shell
just release-validate-core
```

This validates core release and citation metadata, builds both the wheel and
source archive, rejects provider files in either artifact, applies strict
metadata checks and runs the installed-core test suite. Provider compatibility
checks remain part of ordinary repository CI, but provider artifacts are not
release artifacts.

## 2. Run a non-publishing workflow check

Before merging a release PR, dispatch the workflow on its branch:

```shell
gh workflow run release.yaml \
  --repo ACCIDDA/op_system \
  --ref <branch-name> \
  --field release-scope=core \
  --field publish-target=none \
  --field create-github-release=false \
  --field deploy-docs=false
```

The run validates and uploads only `op-system` artifacts. It performs no
package publication, GitHub release creation or documentation deployment.

## 3. Publish from authoritative main

After exact-commit review, green CI, successful dry run and merge, confirm that
`main` points to the reviewed merge commit. Then dispatch:

```shell
gh workflow run release.yaml \
  --repo ACCIDDA/op_system \
  --field release-scope=core \
  --field publish-target=pypi \
  --field create-github-release=true \
  --field deploy-docs=true
```

Production actions refuse a branch or stale default-branch checkout. The
workflow publishes `op-system`, creates the exact `v<version>` GitHub release
and deploys versioned core documentation. A zero major version is not itself a
prerelease; only explicit alpha, beta and release-candidate versions receive
the prerelease flag.

To test only package-index acceptance, use `publish-target=testpypi` with
release creation and documentation deployment disabled. Branch TestPyPI runs
remain non-authoritative and must not create releases.

## 4. Documentation behavior

Push deployments require the current `main` head and update only mutable
`dev` documentation. Release deployments require the exact tag, refuse to
overwrite an existing exact documentation version, and move `latest` for
final releases or `pre` for explicit prereleases. The deployment helper
prevents Mike from receiving the duplicated `dev dev` arguments.

## 5. Verify the result

Confirm all of the following:

- PyPI serves the intended `op-system` version and its wheel and source archive.
- No provider version was published or changed.
- The GitHub release tag resolves to the reviewed main commit.
- Versioned documentation resolves and the appropriate alias points to it.
- The published source archive contains no `flepimop2-op_system` tree or GPL
  provider license.

GitHub release and package publishing do not themselves prove archival
ingestion. Follow the [citation and archiving plan](citation-and-archiving.md),
verify any existing archive integration without exposing credentials, and
record only identifiers that resolve to the exact release.


## Provider publication

The prepared, unpublished provider 0.13.0 requires `op-system==0.13.0`. The
published pair remains 0.12.0. Publish the core
first. Before provider publication, run `python scripts/release_validate.py
--scope provider` and `just build-all-provider`, obtain independent review and
green current-head CI, and complete a non-publishing workflow run:

```shell
gh workflow run release.yaml --repo ACCIDDA/op_system \
  --ref <reviewed-branch> --field release-scope=provider \
  --field publish-target=none \
  --field create-github-release=false
```

PyPI must configure a separate trusted publisher for the
`flepimop2-op-system` distribution: owner `ACCIDDA`, repository `op_system`,
workflow `release.yaml`, without a GitHub environment. Core publisher
configuration does not authorize the provider distribution. Coordinate provider publication
with the FlepiMoP2 maintainers. After exact-head validation and core publication,
use the same command from authoritative main with `publish-target=pypi` and
`create-github-release=true`. Verify both artifacts and their exact dependencies
on PyPI before calling the provider released. Keep the MIT core and GPL provider
artifacts and release tags separate.


## Shared trusted-publisher workflow

Both distributions publish through `release.yaml`; PyPI publisher identity includes
the workflow filename. Select `release-scope=core` (the default) or
`release-scope=provider`. Each scope has separate validation, artifacts, OIDC
upload and release-tag jobs. A provider dispatch skips every core job and cannot
re-upload the existing core. Provider dispatches must set `deploy-docs=false`;
only core releases deploy core documentation. The former `release-provider.yaml`
entry point has been removed. Existing provider publishers that authorize
`release.yaml` can continue to use that identity, without a GitHub environment.

For a provider dry run, use:

```shell
gh workflow run release.yaml --repo ACCIDDA/op_system --ref <reviewed-branch> \
  --field release-scope=provider --field publish-target=none \
  --field create-github-release=false --field deploy-docs=false
```

After review, green CI and the dry run, publish from `main` with
`publish-target=pypi` and `create-github-release=true`, retaining
`release-scope=provider` and `deploy-docs=false`.
