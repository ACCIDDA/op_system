"""Reject missing public anchors, stale record tables and rendered private APIs."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path


def check(root: Path, site: Path) -> list[str]:
    """Compare the built site with the reviewed public inventory and notes.

    Args:
        root: Source checkout containing the checked inventory and notes.
        site: Complete strict MkDocs build output.

    Returns:
        Missing/stale/private-reference findings; empty only for a complete match.
    """
    inventory = json.loads((root / "scripts/api_inventory.json").read_text())
    errors = []
    for row in inventory["entries"]:
        page, anchor = row["reference"].split("#")
        path = site / page
        if not path.is_file() or f'id="{anchor}"' not in path.read_text():
            errors.append(f"Missing reference: {row['import']}")
            continue
        if row["scope"] != "typing":
            source = path.read_text()
            errors.extend(
                f"Missing method reference: {row['import']}.{method}"
                for method in row["owned_methods"]
                if f'id="{anchor}.{method}"' not in source
            )
    provider = [row for row in inventory["entries"] if row["scope"] == "provider"]
    if provider != json.loads(
        (root / "flepimop2-op_system/tests/api_inventory.json").read_text()
    ):
        errors.append("Provider inventory copies disagree")
    for path in (site / "api-reference").glob("*/index.html"):
        source = path.read_text()
        errors.extend(
            f"Private reference: {anchor}"
            for anchor in re.findall(r'id="([^"]+)"', source)
            if anchor.startswith(("op_system.", "flepimop2."))
            and any(
                part.startswith("_") and part != "__version__"
                for part in anchor.split(".")
            )
        )
    return errors + _table_errors(root, site)


def _table_errors(root: Path, site: Path) -> list[str]:
    """Return discrepancies between source field contracts and rendered tables."""
    errors = []
    for notes in (root / "scripts/api_reference_notes").glob("*.md"):
        page = site / "api-reference" / notes.stem / "index.html"
        if not page.is_file():
            errors.append(f"Missing notes page: {notes.stem}")
            continue
        rendered = page.read_text()
        for section in re.split(r"\n### ", notes.read_text())[1:]:
            name = section.splitlines()[0]
            expected = re.findall(r"^\| `([^`]+)` \| (.*?) \|$", section, re.MULTILINE)
            if not expected:
                continue
            marker = f'id="{name.lower()}"'
            if marker not in rendered:
                errors.append(f"Missing record table: {name}")
                continue
            content = rendered.split(marker, 1)[1].split("<h3", 1)[0]
            actual = re.findall(
                r"<td><code>([^<]+)</code></td>\s*<td>(.*?)</td>", content, re.DOTALL
            )
            normalized = [
                (
                    field,
                    " ".join(
                        html.unescape(re.sub(r"<[^>]+>", "", description)).split()
                    ),
                )
                for field, description in actual
            ]
            expected = [
                (field, " ".join(description.replace("`", "").split()))
                for field, description in expected
            ]
            if normalized != expected:
                errors.append(f"Stale record table: {name}")
    return errors


def main() -> None:
    """Fail the documentation gate on any inventory or rendering discrepancy.

    Raises:
        SystemExit: A public anchor, table or member filter differs from source.
    """
    root = Path(__file__).resolve().parents[1]
    errors = check(root, root / "site")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Public API anchors, record tables and private-member exclusions verified")


if __name__ == "__main__":
    main()
