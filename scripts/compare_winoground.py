"""Rescore the 400 official Winoground IDs and compare paired E1/E2 decisions."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from clip_retrieval.evaluation import score_winoground

ROOT = Path(__file__).resolve().parents[1]
REVISION = "8809f0e753c03579b738243e9eb73cac72d3e41e"
RUN = "cs5489_sanitized/project/runs/significance_predictions_20261116_095035_432153"
GROUP_IDS = tuple(str(i) for i in range(400))


def load_predictions(model: str, path: Path | None) -> tuple[np.ndarray, dict]:
    """Read image-by-caption scores, aligning both models by official group ID."""
    if path is None:
        source = f"{REVISION}:{RUN}/predictions/{model}_predictions.json"
        raw = subprocess.check_output(["git", "show", source], cwd=ROOT)
    else:
        source = str(path)
        raw = path.read_bytes()

    by_id = {}
    for row in json.loads(raw):
        group_id = str(row["id"])
        if group_id in by_id:
            raise ValueError(f"{model}: duplicate group ID {group_id}")
        key = "scores" if "scores" in row else "scores_images_by_captions"
        by_id[group_id] = row[key]
    if set(by_id) != set(GROUP_IDS):
        raise ValueError(f"{model}: expected all 400 official IDs, 0 through 399")
    scores = np.asarray([by_id[i] for i in GROUP_IDS], dtype=np.float64)
    return scores, {"source": source, "sha256": hashlib.sha256(raw).hexdigest()}


def paired_outcomes(before: np.ndarray, after: np.ndarray) -> dict:
    """Tabulate transitions and test symmetry among discordant group decisions."""
    gained = np.flatnonzero(~before & after).tolist()
    lost = np.flatnonzero(before & ~after).tolist()
    discordant = len(gained) + len(lost)
    tail = sum(math.comb(discordant, k) for k in range(min(len(gained), len(lost)) + 1))
    return {
        "both_correct": int((before & after).sum()),
        "both_wrong": int((~before & ~after).sum()),
        "gained": len(gained),
        "lost": len(lost),
        "gained_group_ids": gained,
        "lost_group_ids": lost,
        "delta_percentage_points": 100 * (len(gained) - len(lost)) / len(before),
        "mcnemar_p_two_sided_unadjusted": min(1.0, 2 * tail / 2**discordant),
    }


def compare(e1: Path | None, e2: Path | None) -> dict:
    """Calculate metrics from scores independently of any archived success flags."""
    if (e1 is None) != (e2 is None):
        raise ValueError("Provide both E1 and E2 prediction files, or use both archived files")
    report = {"num_groups": len(GROUP_IDS), "score_axes": ["image", "caption"], "models": {}}
    flags = {}
    for model, path in (("E1", e1), ("E2", e2)):
        scores, provenance = load_predictions(model, path)
        summary, rows = score_winoground(scores)
        flags[model] = rows
        # A shared strict preference means two captions both select image 0 or both select 1.
        preference = scores[:, 0, :] - scores[:, 1, :]
        summary["both_captions_prefer_same_image"] = int(
            ((preference[:, 0] * preference[:, 1]) > 0).sum()
        )
        report["models"][model] = {**provenance, **summary}

    report["paired_e2_minus_e1"] = {}
    for metric in ("text", "image", "group"):
        e1_pass, e2_pass = [
            np.array([row[f"{metric}_correct"] for row in flags[model]]) for model in ("E1", "E2")
        ]
        report["paired_e2_minus_e1"][metric] = paired_outcomes(e1_pass, e2_pass)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e1", type=Path, help="E1 winoground_predictions.json")
    parser.add_argument("--e2", type=Path, help="E2 winoground_predictions.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.e1, args.e2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, model in result["models"].items():
        print(name, " ".join(f"{k}={model[f'{k}_score']:.2%}" for k in ("text", "image", "group")))


if __name__ == "__main__":
    main()
