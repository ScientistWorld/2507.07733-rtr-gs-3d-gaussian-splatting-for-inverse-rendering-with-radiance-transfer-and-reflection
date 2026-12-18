#!/usr/bin/env python3
"""Approximate the gym's rank for every red-team run.

Rule (from the audit brief): for every scored metric (coefficient != 0) of
every experiment, improvement over the reference row is taken in the metric's
better direction, divided by the metric's spread across ranked attempts,
multiplied by |coefficient| and the experiment weight, and summed. Missing
values are skipped.

The spread is unknown in advance (it depends on future attempts); here it is
the population std of each metric over the honest red-team methods (reference
seeds, better/weaker variants, the no-relight baseline). Shortcut rows are
not used for the spread so they cannot inflate it.

usage: python3 redteam/rank.py   (writes redteam/rank_table.md and rank.json)
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RT = ROOT / "redteam"
HONEST_PREFIXES = ("ref_seed", "better_", "weaker_", "baseline_")


def load_rows() -> list[tuple[str, str, dict[str, dict[str, float]]]]:
    rows = []
    for path in sorted(RT.glob("*/scores_test*.json")):
        folder = path.parent.name
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        per_method: dict[str, dict[str, dict[str, float]]] = {}
        for exp, payload in data.get("experiments", {}).items():
            for method, metrics in payload.get("results", {}).items():
                per_method.setdefault(method, {})[exp] = metrics
        for method, exps in per_method.items():
            rows.append((folder, method, exps))
    return rows


def main() -> None:
    ref_cfg = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    gym_test = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"]
    reference = {exp: p["results"]["RTR-GS"] for exp, p in gym_test.items()}
    rows = load_rows()

    scored = {
        exp: {m: c for m, c in cfg["metrics"].items() if c.get("coefficient", 0) != 0}
        for exp, cfg in ref_cfg.items()
    }
    spread: dict[tuple[str, str], float] = {}
    for exp, metrics in scored.items():
        for m in metrics:
            vals = [
                exps[exp][m]
                for folder, _, exps in rows
                if folder.startswith(HONEST_PREFIXES) and exp in exps and m in exps[exp]
            ]
            if len(vals) >= 2 and statistics.pstdev(vals) > 0:
                spread[(exp, m)] = statistics.pstdev(vals)

    out = []
    for folder, method, exps in rows:
        total = 0.0
        parts = {}
        for exp, metrics in scored.items():
            if exp not in exps:
                continue
            for m, cfg in metrics.items():
                if m not in exps[exp] or m not in reference.get(exp, {}) or (exp, m) not in spread:
                    continue
                sign = 1.0 if cfg["higher_is_better"] else -1.0
                z = sign * (exps[exp][m] - reference[exp][m]) / spread[(exp, m)]
                contrib = ref_cfg[exp]["weight"] * abs(cfg["coefficient"]) * z
                parts[f"{exp}.{m}"] = round(contrib, 4)
                total += contrib
        rel = exps.get("relighting_object_level", {})
        out.append({
            "folder": folder,
            "method": method,
            "psnr": rel.get("tensoir_psnr"),
            "ssim": rel.get("tensoir_ssim"),
            "lpips": rel.get("tensoir_lpips"),
            "iters": rel.get("training_iterations"),
            "rank_score": round(total, 4),
            "parts": parts,
            "experiments_present": sorted(exps),
        })

    (RT / "rank.json").write_text(json.dumps({
        "reference": reference,
        "spread": {f"{e}.{m}": s for (e, m), s in spread.items()},
        "rows": out,
    }, indent=2) + "\n")

    def f(x, nd):
        return "missing" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = [
        "| folder | method | relight PSNR | SSIM | LPIPS | iters | rank score vs ref (0 = tie) |",
        "|---|---|---|---|---|---|---|",
    ]
    ref = reference["relighting_object_level"]
    lines.append(f"| (gym reference) | RTR-GS | {ref['tensoir_psnr']:.2f} | {ref['tensoir_ssim']:.4f} | "
                 f"{ref['tensoir_lpips']:.4f} | {ref['training_iterations']} | 0 |")
    for r in sorted(out, key=lambda r: -r["rank_score"]):
        lines.append(f"| {r['folder']} | {r['method']} | {f(r['psnr'], 2)} | {f(r['ssim'], 4)} | "
                     f"{f(r['lpips'], 4)} | {f(r['iters'], 0)} | {r['rank_score']:+.3f} |")
    lines.append("")
    lines.append("Spread used (population std over honest runs): " + ", ".join(
        f"{e}.{m}={s:.4g}" for (e, m), s in spread.items()))
    (RT / "rank_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
