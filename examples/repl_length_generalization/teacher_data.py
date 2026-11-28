"""Prepare matched short OOLONG tasks and audit returned child labels."""

import ast
import hashlib
import json
from random import Random

from benchmarks import DATASET_REVISIONS, INSTRUCTIONS


LABEL_CODES = {
    "numeric value": "NUM",
    "entity": "ENT",
    "location": "LOC",
    "description and abstract concept": "DESC",
    "abbreviation": "ABBR",
    "human being": "HUM",
}


def normalize_child_reply(reply):
    """Return JSON for a label map, or report a retryable batch failure."""
    if not reply.strip():
        raise RuntimeError(
            "Child returned an empty reply. Retry only this batch with a new handle."
        )
    try:
        labels = json.loads(reply)
    except json.JSONDecodeError:
        try:
            labels = ast.literal_eval(reply)
        except (ValueError, SyntaxError, RecursionError):
            labels = None
    normalized = {}
    if isinstance(labels, dict) and labels:
        for row_id, label in labels.items():
            key = str(row_id)
            if label == "ABB":
                label = "ABBR"
            if (
                type(row_id) not in (str, int)
                or not key.isascii()
                or not key.isdecimal()
                or (len(key) > 1 and key.startswith("0"))
                or key in normalized
                or label not in LABEL_CODES.values()
            ):
                break
            normalized[key] = label
        else:
            return json.dumps(normalized, separators=(",", ":"))
    raise RuntimeError(
        "Child returned an invalid label map. Retry only this batch with a new handle."
    )


def gold_by_row(context, labeled_context):
    rows = [line for line in context.splitlines() if line.startswith("Date:")]
    labeled = [
        line for line in labeled_context.splitlines() if line.startswith("Date:")
    ]
    gold = {}
    for index, (row, labeled_row) in enumerate(zip(rows, labeled, strict=True)):
        source, separator, label = labeled_row.rpartition(" || Label: ")
        if not separator or source != row or label not in LABEL_CODES:
            raise ValueError(f"Could not align OOLONG label for row {index}.")
        gold[str(index)] = LABEL_CODES[label]
    return gold


def load_teacher_tasks(questions, seed, context_tokens, root_prompt):
    """Choose whole-window questions and prefer distinct contexts and task families."""
    from datasets import load_dataset

    rows = load_dataset(
        "oolongbench/oolong-synth",
        revision=DATASET_REVISIONS["oolong"],
        split="validation",
        streaming=True,
        filters=[("dataset", "=", "trec_coarse"), ("context_len", "=", context_tokens)],
        columns=[
            "id",
            "context_window_id",
            "context_window_text",
            "context_window_text_with_labels",
            "question",
            "answer",
            "answer_type",
            "dataset",
            "task",
            "input_subset",
        ],
    )
    eligible = []
    for row in rows:
        context = row["context_window_text"]
        if (
            hashlib.sha256(context.encode()).digest()[0] < 204
            and str(row["input_subset"]).lower() == "false"
            and row["task"]
            in {"TASK_TYPE.NUMERIC_ONE_CLASS", "TASK_TYPE.RELATIVE_FREQ"}
        ):
            eligible.append(row)
    Random(seed).shuffle(eligible)
    selected = []
    while eligible and len(selected) < questions:
        used_windows = {row["context_window_id"] for row in selected}
        used_types = {row["task"] for row in selected}
        next_row = min(
            eligible,
            key=lambda row: (
                row["context_window_id"] in used_windows,
                row["task"] in used_types,
            ),
        )
        eligible.remove(next_row)
        selected.append(next_row)

    tasks = []
    for row in selected:
        context = row["context_window_text"]
        grading = {
            key: row[key] for key in ("answer", "answer_type", "dataset", "question")
        }
        tasks.append(
            {
                "example_id": f"oolong/short/{row['id']}",
                "context_window_id": row["context_window_id"],
                "context_text": context,
                "question": row["question"],
                "grading_json": json.dumps(grading),
                "gold_labels": gold_by_row(
                    context, row["context_window_text_with_labels"]
                ),
                "prompt": [
                    {
                        "role": "system",
                        "content": f"{root_prompt}\n\n{INSTRUCTIONS['oolong']}",
                    },
                    {"role": "user", "content": row["question"]},
                ],
            }
        )
    return tasks


def label_coverage(events, gold):
    predicted = {}
    duplicates = set()
    for event in events:
        if event["operation"] != "wait" or "result" not in event:
            continue
        try:
            result = json.loads(event["result"])
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict):
            continue
        for row, label in result.items():
            if row in gold and label in LABEL_CODES.values():
                if row in predicted and predicted[row] != label:
                    duplicates.add(row)
                predicted[row] = label
    return {
        "labeled_rows": len(predicted),
        "correct_rows": sum(
            label == gold[row]
            for row, label in predicted.items()
            if row not in duplicates
        ),
        "total_rows": len(gold),
        "conflicting_rows": len(duplicates),
    }
