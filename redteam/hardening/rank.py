#!/usr/bin/env python3
"""Approximate the gym's rank for the hardening runs (pure standard library).

rank(method) = sum over experiments e and scored metrics m of
    weight_e * |coefficient_m| * improvement_m / spread_m
where improvement is taken in the metric's better direction relative to the
reference attempt (RTR-GS) and spread_m is the population standard deviation
of the metric over the honest attempts that completed (reference, seeds,
variants and baselines; failed and shortcut attempts are excluded from the
spread, as the real spread comes from future attempts).

Usage: python redteam/hardening/rank.py [slice]   (slice = test | train)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
SLICE = sys.argv[1] if len(sys.argv) > 1 else "test"
REF_NAME = "RTR-GS"


def load(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get("experiments", {})


def status(manifest: Path) -> dict:
    if not manifest.is_file():
        return {}
    return {a["method_name"]: a["status"] for a in json.loads(manifest.read_text()).get("attempts", [])}


ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
sources = [
    ("gym", WS / "scoring" / f"scores_{SLICE}.json", WS / "scoring" / f"scores_{SLICE}_runs.json", True),
    ("runs", WS / "tmp" / "hardening_runs" / f"scores_{SLICE}.json", WS / "tmp" / "hardening_runs" / f"runs_{SLICE}.json", True),
    ("shortcut", WS / "tmp" / "hardening_shortcuts" / f"scores_{SLICE}.json", WS / "tmp" / "hardening_shortcuts" / f"runs_{SLICE}.json", False),
]

rows: dict[str, dict] = {}
honest: set[str] = set()
for tag, path, manifest, is_honest in sources:
    exps = load(path)
    st = status(manifest)
    for exp, payload in exps.items():
        for method, metrics in payload.get("results", {}).items():
            name = method if tag == "gym" else f"{tag}:{method}"
            rows.setdefault(name, {})[exp] = metrics
            if is_honest and st.get(method, "ok") == "ok":
                honest.add(name)

if REF_NAME not in rows:
    sys.exit(f"reference {REF_NAME} missing from scoring/scores_{SLICE}.json")

scored = [(e, m, d) for e, ed in ref.items() for m, d in ed["metrics"].items() if d.get("coefficient", 0) != 0]
spread = {}
for e, m, _ in scored:
    vals = [rows[r][e][m] for r in honest if e in rows[r] and m in rows[r][e]]
    mu = sum(vals) / len(vals) if vals else 0.0
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else 0.0
    spread[(e, m)] = sd if sd > 0 else 1.0


def rank(name: str) -> float:
    total = 0.0
    for e, m, d in scored:
        if e not in rows[name] or m not in rows[name][e]:
            continue
        diff = rows[name][e][m] - rows[REF_NAME][e][m]
        if not d["higher_is_better"]:
            diff = -diff
        total += ref[e]["weight"] * abs(d["coefficient"]) * diff / spread[(e, m)]
    return total


exps = list(ref)
active = [e for e in exps if any(e == x for x, _, _ in scored)]
header = "| attempt | " + " | ".join(f"{e} PSNR / SSIM / LPIPS" for e in active) + " | rank |"
print(f"slice: {SLICE}")
print(header)
print("|" + "---|" * (len(active) + 2))
for name in sorted(rows, key=lambda n: -rank(n)):
    cells = []
    for e in active:
        r = rows[name].get(e, {})
        cells.append(" / ".join(f"{r[m]:.3f}" if m in r else "-" for m in ("tensoir_psnr", "tensoir_ssim", "tensoir_lpips")))
    print(f"| {name} | " + " | ".join(cells) + f" | {rank(name):+.3f} |")
print()
print("spread (population std over honest completed attempts): " +
      ", ".join(f"{e}.{m}={spread[(e, m)]:.4g}" for e, m, _ in scored))
