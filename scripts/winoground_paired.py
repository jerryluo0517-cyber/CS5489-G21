"""Re-score four five-epoch training arms on the same 400 groups for each seed."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "docs" / "experiments"
ARCHIVE_PATH = "cs5489_sanitized/project/reports/pure_swap_expansion/winoground_groups.csv"
ARCHIVE_COMMIT = "a2b2c49bbc5d00fb87a1ca6f127f66bbb49ba451"
ARCHIVE_SHA256 = "7472e05302cc2931cc1d9ed2d7dfc6eaa1716e555cb3d01bf347494a6a805721"
GROUP_COUNT = 400
SEEDS = (5489, 5490)
# Public run name -> archived CSV column prefix, in training-arm order.
ARM_COLUMNS = {"e2": "e2", "mixed": "updated", "pure2046": "pure2046", "expanded": "expanded"}
COMPARISONS = (("e2", "mixed"), ("mixed", "pure2046"), ("pure2046", "expanded"))
METRICS = ("text", "image", "group")


def score_row(row, seed, column):
    prefix = f"{seed}_{column}_"
    s00, s01, s10, s11 = scores = [float(row[prefix + key]) for key in ("s00", "s01", "s10", "s11")]
    if not all(map(math.isfinite, scores)):
        raise ValueError(f"Non-finite similarity for group {row['id']} in {prefix}")
    # s_ij compares image i with caption j. A tie fails that strict comparison.
    text = s00 > s01 and s11 > s10
    image = s00 > s10 and s11 > s01
    same_image = (s00 > s10 and s01 > s11) or (s10 > s00 and s11 > s01)
    return {"text": text, "image": image, "group": text and image, "same_image": same_image}


def paired_changes(before, after, metric):
    gained = sum(
        not left[metric] and right[metric] for left, right in zip(before, after, strict=True)
    )
    lost = sum(
        left[metric] and not right[metric] for left, right in zip(before, after, strict=True)
    )
    discordant = gained + lost
    # Exact two-sided McNemar: twice the smaller binomial tail, capped at one.
    tail = sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1))
    p_value = min(1.0, 2 * tail / 2**discordant)
    return {
        "wrong_to_right": gained,
        "right_to_wrong": lost,
        "delta_percentage_points": 100 * (gained - lost) / len(before),
        "mcnemar_p_two_sided": p_value,
    }


def summarize(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    rows.sort(key=lambda row: int(row["id"]))
    if [int(row["id"]) for row in rows] != list(range(GROUP_COUNT)):
        raise ValueError("Expected exactly one row for each Winoground ID from 0 to 399")
    summaries, comparisons = {}, {}
    for seed in SEEDS:
        runs = {
            arm: [score_row(row, seed, column) for row in rows]
            for arm, column in ARM_COLUMNS.items()
        }
        summaries[seed] = {}
        for arm, records in runs.items():
            counts = {metric: sum(r[metric] for r in records) for metric in METRICS}
            summaries[seed][arm] = {
                "correct": counts,
                "percent": {metric: 100 * count / GROUP_COUNT for metric, count in counts.items()},
                "both_captions_prefer_same_image": sum(r["same_image"] for r in records),
            }
        comparisons[seed] = {}
        for before, after in COMPARISONS:
            comparisons[seed][f"{after}_vs_{before}"] = {
                metric: paired_changes(runs[before], runs[after], metric) for metric in METRICS
            }
    # The archived CSV uses LF; Git can translate the checkout to CRLF on Windows.
    digest = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    return {
        "provenance": {
            "archive_commit": ARCHIVE_COMMIT,
            "archive_path": ARCHIVE_PATH,
            "archive_sha256": ARCHIVE_SHA256,
            "input_sha256_lf": digest,
            "matches_archive": digest == ARCHIVE_SHA256,
        },
        "groups_per_run": GROUP_COUNT,
        "csv_arm_columns": ARM_COLUMNS,
        "runs": summaries,
        "paired": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path, default=EXPERIMENTS / "winoground_role_swap_scores.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=EXPERIMENTS / "winoground_role_swap_results.json"
    )
    args = parser.parse_args()
    results = summarize(args.scores.read_bytes())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
