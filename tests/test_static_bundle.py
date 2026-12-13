"""The built panel (src/storeguard/cloud/static) is complete.

13.12: merging two pull requests that both rebuilt the panel kept one's
index.html and the other's files; index.html asked for a style sheet that
no longer existed and the store's panel showed as bare text. After a merge
like that: `npm run build` in src/storeguard/cloud/frontend and commit.
"""

from __future__ import annotations

import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "src" / "storeguard" / "cloud" / "static"


def test_index_html_only_asks_for_files_that_exist() -> None:
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    wanted = re.findall(r'(?:src|href)="(?:/static/)?(assets/[^"]+)"', html)
    assert any(w.endswith(".js") for w in wanted) and any(w.endswith(".css") for w in wanted)
    missing = [w for w in wanted if not (STATIC / w).is_file()]
    assert not missing, f"index.html asks for missing files {missing}: rebuild the panel (npm run build)"


def test_no_leftover_bundles() -> None:
    """Old builds left next to the current one mean a merge mixed two builds."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    bundles = [p.name for p in (STATIC / "assets").glob("index-*.*")]
    stale = [b for b in bundles if b not in html]
    assert not stale, f"assets no page uses: {stale}: rebuild the panel (npm run build)"
