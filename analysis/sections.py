"""Per-experiment sections of the manuscript analysis.

The analysis scripts (analysis/v3.py, audit_v3_tables.py, verify_v3.py) compute the manuscript's tables and macros
from the paper parameter grid (e.g. batch 16, the recurring trace). For the paper profile every section must succeed
(errors propagate, outputs are unchanged). For the reduced profiles (smoke, dev) a section whose cells do not exist in
the reduced grid is skipped and recorded, so the remaining sections, the verification and the campaign report still
run. Skipped sections are listed in <evidence root>/analysis/skipped_sections.json.
"""
from __future__ import annotations

import contextlib
import json
import os

STRICT = os.environ.get("NWDAF_PROFILE", "paper") == "paper"
SKIPPED: list[dict] = []


@contextlib.contextmanager
def section(script: str, name: str):
    try:
        yield
    except Exception as e:  # noqa: BLE001
        if STRICT:
            raise
        SKIPPED.append({"script": script, "section": name, "error": f"{type(e).__name__}: {e}"[:300]})
        print(f"[analysis] {script}: section {name} skipped ({os.environ.get('NWDAF_PROFILE')} profile): {type(e).__name__}: {e}")


def write_skipped(results_root) -> None:
    if STRICT:
        return
    from pathlib import Path
    p = Path(results_root) / "analysis" / "skipped_sections.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(p.read_text()) if p.exists() else []
    scripts = {s["script"] for s in SKIPPED}
    keep = [s for s in old if s["script"] not in scripts]
    p.write_text(json.dumps(keep + SKIPPED, indent=1) + "\n", newline="\n")
