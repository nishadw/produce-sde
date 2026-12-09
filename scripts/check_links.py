"""Fail if any relative link in a tracked Markdown file points at a path that does not exist.

python scripts/check_links.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

LINK = re.compile(r"\]\(([^)\s]+)\)")


def broken_links(repo: Path) -> list[str]:
    files = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "*.md"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.split()
    bad = []
    for f in files:
        p = repo / f
        if not p.exists():
            continue
        for n, line in enumerate(p.read_text().splitlines(), 1):
            for t in LINK.findall(line):
                if re.match(r"^(https?:|mailto:|#)", t):
                    continue
                if not (p.parent / t.split("#")[0]).exists():
                    bad.append(f"{f}:{n}: {t}")
    return bad


if __name__ == "__main__":
    bad = broken_links(Path(__file__).resolve().parents[1])
    print("\n".join(bad) or "all relative links resolve")
    sys.exit(1 if bad else 0)
