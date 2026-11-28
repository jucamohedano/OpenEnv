# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["matplotlib"]
# ///
"""Plot before and after GRPO scores on the same benchmark examples."""

import argparse
import json
from pathlib import Path
from statistics import mean


def compare(before, after, repl_only=None):
    runs = {"Before GRPO": before, "After GRPO": after}
    if repl_only is not None:
        if repl_only["child_model"] is not None:
            raise ValueError("The REPL-only evaluation has children enabled.")
        runs["After GRPO, REPL only"] = repl_only
    reference_ids = [row["id"] for row in before["episodes"]]
    if not reference_ids or len(reference_ids) != len(set(reference_ids)):
        raise ValueError("Evaluations need nonempty, unique example IDs.")

    results = {}
    for label, run in runs.items():
        episodes = run["episodes"]
        if [row["id"] for row in episodes] != reference_ids:
            raise ValueError("Evaluations used different example IDs or order.")
        for key in ("benchmark", "dataset_revision", "length", "seed"):
            if run[key] != before[key]:
                raise ValueError(f"Evaluation settings differ: {key}")
        if run is not repl_only and (
            run["child_model"] != before["child_model"]
            or run["protocol"] != before["protocol"]
        ):
            raise ValueError(
                "Before and after must use the same prompts and child configuration."
            )
        if run is repl_only and (
            run["model"] != after["model"]
            or any(
                run["protocol"][key] != after["protocol"][key]
                for key in (
                    "temperature",
                    "max_turns",
                    "max_completion_length",
                )
            )
        ):
            raise ValueError(
                "The REPL-only run must use the trained model and the same generation limits."
            )
        results[label] = {
            "model": run["model"],
            "examples": len(episodes),
            "mean_score": mean(row["score"] for row in episodes),
            "submitted": sum(bool(row["answer"]) for row in episodes),
            "launched_child": sum(row["child_launches"] > 0 for row in episodes),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--repl-only", type=Path)
    parser.add_argument("--trainer-state", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    before, after = (json.loads(path.read_text()) for path in (args.before, args.after))
    repl_only = json.loads(args.repl_only.read_text()) if args.repl_only else None
    results = compare(before, after, repl_only)
    history = json.loads(args.trainer_state.read_text())["log_history"]
    history = [row for row in history if "reward" in row]
    if not history:
        raise ValueError("The trainer state contains no logged rewards.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (curve, scores) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    curve.plot([row["step"] for row in history], [row["reward"] for row in history])
    curve.set(
        title="Training on short examples",
        xlabel="Optimizer step",
        ylabel="Mean reward",
        ylim=(0, 1),
    )

    scores.barh(list(results), [row["mean_score"] for row in results.values()])
    scores.invert_yaxis()
    scores.set(
        title=f"{before['benchmark']} ({before['length']}, n={len(before['episodes'])})",
        xlabel="Mean benchmark score",
        xlim=(0, 1),
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output_dir / "results.png", dpi=160)
    plt.close(figure)
    summary = {
        "benchmark": before["benchmark"],
        "length": before["length"],
        "grpo_score_change": results["After GRPO"]["mean_score"]
        - results["Before GRPO"]["mean_score"],
        "models": results,
    }
    (args.output_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
