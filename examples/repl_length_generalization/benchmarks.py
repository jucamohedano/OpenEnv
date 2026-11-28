"""Dataset selection and answer graders for the length-generalization example."""

# The reference answer graders below are adapted from Alex L. Zhang and
# collaborators: https://github.com/alexzhang13/harness-cg/tree/main/environments/real
# MIT License
#
# Copyright (c) 2026 az
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import ast
import hashlib
import json
import random
import re
from datetime import datetime
from itertools import combinations
from typing import Any

import dateutil.parser

DATASET_REVISIONS = {
    "oolong": "f0d59eaf0febf130664cfceb710436c8e3216b2b",
    "graphwalks": "be6cc6ecf9b4d495b07d1ff53d2a16598e90fed7",
    "longbenchpro": "4996884deae51f5e5d23c88da9d857fc54e5fa15",
}
GRAPH_SPLITS = {
    "short": "graphwalks_128k_and_shorter.parquet",
    "long": "graphwalks_256k_to_1mil.parquet",
}
BENCHMARKS = ("oolong", "graphwalks", "longbenchpro")

INSTRUCTIONS = {
    "oolong": """Classify questions by the kind of answer they ask for: numeric value,
    entity, location, description and abstract concept, abbreviation, or human being.
    Split the context into manageable batches of lines. Preserve row order and use a
    single label per line. Use Python to check counts and compute the requested aggregate.
    Submit just the requested count, label, user ID, date, or comparison.""",
    "graphwalks": """Parse the graph edges after 'Here is the graph to operate on'.
    Follow the last Operation line. For breadth-first search, return the nodes at the
    exact shortest-path depth. For parents of a node, use incoming edges. Submit the
    node IDs as a Python list using print(FINAL_VAR("nodes")). Use Python to traverse
    the complete edge list.""",
    "longbenchpro": """Find the relevant parts of the document. Use focused evidence
    checks when the question requires information from multiple passages. Follow the
    question's exact output format, including multiple lines when requested.""",
}


def _to_nodes(answer: Any) -> list[str]:
    """Node ids from a list, or from the last 'Final Answer: [...]' / bare '[...]' line."""
    if isinstance(answer, (list, tuple)):
        return [str(x).strip().strip("'\"") for x in answer if str(x).strip()]
    if not isinstance(answer, str):
        answer = str(answer)
    text = answer.strip()
    m = None
    for line in reversed(text.splitlines()):
        m = re.search(r"final answer:\s*\[(.*?)\]\s*$", line, flags=re.IGNORECASE)
        if m:
            break
    if m is None:
        for line in reversed(text.splitlines()):
            m = re.search(r"^\s*\[(.*?)\]\s*$", line)
            if m:
                break
    if m is None:
        return []
    inner = m.group(1).strip()
    if not inner:
        return []
    return [tok.strip().strip("'\"") for tok in inner.split(",") if tok.strip()]


def _f1_nodes(pred: list[str], gold: list[str]) -> float:
    pred_set, gold_set = set(pred), set(gold)
    if not gold_set and not pred_set:
        return 1.0  # an empty gold set answered with an empty set
    overlap = len(pred_set & gold_set)
    recall = overlap / len(gold_set) if gold_set else 0.0
    precision = overlap / len(pred_set) if pred_set else 0.0
    if recall + precision == 0:
        return 0.0
    return 2 * recall * precision / (recall + precision)


# Per-task metrics, as in the upstream LongBench-Pro evaluation code.
def _fix(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _normalize_pred(pred: str) -> list[str]:
    if "[Answer]" in pred:
        pred = pred[pred.rfind("[Answer]") + len("[Answer]") :]
    elif "[答案]" in pred:
        pred = pred[pred.rfind("[答案]") + len("[答案]") :]
    pred = pred.lower()
    return [s for line in pred.split("\n") if (s := _fix(line.strip()))]


def _normalize_answers(answers):
    return [_fix(a.lower().strip()) for a in answers]


def _accuracy(answers, pred):
    a, p = _normalize_answers(answers), _normalize_pred(pred)
    return 0.0 if not a or not p else (1.0 if a[0] == p[0] else 0.0)


def _f1(answers, pred):
    a, p = set(_normalize_answers(answers)), set(_normalize_pred(pred))
    common = a & p
    if not common or not p or not a:
        return 0.0
    P, R = len(common) / len(p), len(common) / len(a)
    return 0.0 if P + R == 0 else 2 * P * R / (P + R)


def _sub_em(answers, pred):
    a, p = _normalize_answers(answers), _normalize_pred(pred)
    if not a or not p:
        return 0.0
    found = sum(1.0 for x in a if x in p)
    return found / len(a)


def _ndcg(answers, pred):
    a, p = _normalize_answers(answers), _normalize_pred(pred)
    k = len(a)
    if k == 0 or not p:
        return 0.0
    import pytrec_eval

    qrel = {"query": {x: len(a) - i for i, x in enumerate(a)}}
    run = {"query": {x: len(p) - i for i, x in enumerate(p)}}
    ev = pytrec_eval.RelevanceEvaluator(qrel, {f"ndcg_cut.{k}"})
    scores = ev.evaluate(run)
    return sum(s[f"ndcg_cut_{k}"] for s in scores.values()) / len(scores)


def _pairwise(answers, pred):
    a, p = _normalize_answers(answers), _normalize_pred(pred)
    if len(a) < 2 or len(p) < 2:
        return 0.0
    total = len(p) * (len(p) - 1) // 2
    ix = {x: i for i, x in enumerate(p)}
    n_correct = 0
    for x, y in combinations(a, 2):
        if x in ix and y in ix and ix[x] < ix[y]:
            n_correct += 1
    return n_correct / total


# secondary_task prefix -> metric
_TASK_METRIC = {
    "T1.1": "ndcg",
    "T1.2": "ndcg",
    "T2.1": "pairwise_accuracy",
    "T2.2": "pairwise_accuracy",
    "T3.1": "accuracy",
    "T3.2": "accuracy",
    "T5.1": "f1_score",
    "T5.2": "f1_score",
    "T6.1": "sub_em",
    "T6.2": "f1_score",
    "T6.3": "pairwise_accuracy",
    "T7.1": "f1_score",
    "T7.2": "f1_score",
    "T7.3": "f1_score",
    "T8.1": "sub_em",
    "T8.2": "sub_em",
    "T8.3": "sub_em",
    "T9.1": "f1_score",
    "T9.2": "f1_score",
    "T10.1": "sub_em",
    "T10.2": "sub_em",
    "T11.1": "accuracy",
    "T11.2": "accuracy",
}
_METRIC_FN = {
    "accuracy": _accuracy,
    "f1_score": _f1,
    "sub_em": _sub_em,
    "ndcg": _ndcg,
    "pairwise_accuracy": _pairwise,
}


def _compute(sec_task: str, answers: list[str], pred: str) -> float:
    prefix = sec_task.split(" ")[0] if " " in sec_task else sec_task
    fn = _METRIC_FN[_TASK_METRIC.get(prefix, "accuracy")]
    return max(0.0, min(1.0, fn(answers, pred)))


# Grader: the reference OOLONG scorer (abertsch72/oolong eval_helpers.py), applied to the extracted final answer.

COMPARISON_PHRASES = ("more common than", "less common than", "same frequency as")


def _find_comparison_phrase(output: str) -> str | None:
    """Return the last-occurring canonical comparison phrase in ``output``."""
    out_low = output.lower()
    hits = [(out_low.rfind(p), p) for p in COMPARISON_PHRASES if p in out_low]
    return max(hits)[1] if hits else None


_ANSWER_MARKER = re.compile(r"(?:final\s+answer|answer|label)\s*:", re.IGNORECASE)


def _extract_final_answer(output: str) -> str:
    """First line after the last ``Answer:`` / ``Label:`` / ``Final Answer:`` marker, else the last non-empty line."""
    text = (output or "").strip()
    if not text:
        return ""
    hits = list(_ANSWER_MARKER.finditer(text))
    if hits:
        tail = text[hits[-1].end() :].strip()
        cand = tail.splitlines()[0].strip() if tail else ""
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        cand = lines[-1] if lines else text
    return cand.replace("*", "").replace("[", "").replace("]", "").strip()


# Label and user answers must commit to one value (no hedging across labels / ids); otherwise fall back to containment.

# label set per task family, when the question doesn't list it
_LABEL_SETS: dict[str, tuple[str, ...]] = {
    "trec_coarse": (
        "numeric value",
        "entity",
        "location",
        "description and abstract concept",
        "abbreviation",
        "human being",
    ),
    "spam": ("spam", "ham"),
}

# "... where answer is one of the labels: ham, spam." in the question gives the closed set for that row.
_LABEL_LIST_RE = re.compile(r"one of the labels:\s*([^.?\n]+)", re.IGNORECASE)


def _gold_labels(answer: str) -> list[str]:
    """Full parsed gold list, lowercased (the gold may be a tie of 2-3 labels)."""
    try:
        vals = ast.literal_eval(answer)
    except Exception:
        return []
    if not isinstance(vals, (list, tuple)):
        return []
    return [str(v).strip().lower() for v in vals if str(v).strip()]


def _closed_label_set(datapoint: dict, gold_s: str) -> tuple[str, ...]:
    """The task's closed label set, or () if it cannot be established."""
    gold_l = gold_s.strip().lower()
    m = _LABEL_LIST_RE.search(str(datapoint.get("root_prompt", "")))
    if m:
        parsed = tuple(
            x for x in (p.strip().lower() for p in m.group(1).split(",")) if x
        )
        if gold_l in parsed:
            return parsed
    fixed = _LABEL_SETS.get(str(datapoint.get("dataset", "")), ())
    return fixed if gold_l in fixed else ()


def _named_labels(cand: str, labels: tuple[str, ...]) -> set[str]:
    """Labels from the closed set that the candidate actually names."""
    text = " ".join(cand.lower().split())
    return {lab for lab in labels if re.search(rf"\b{re.escape(lab)}\b", text)}


def _score_label(datapoint: dict, cand: str, gold_s: str) -> float | None:
    """Single-committed-label scoring; ``None`` -> caller falls back to legacy."""
    labels = _closed_label_set(datapoint, gold_s)
    if not labels:
        return None
    named = _named_labels(cand, labels)
    if gold_s.strip().lower() not in named:
        return 0.0
    gold_list = set(_gold_labels(str(datapoint.get("answer", "")))) or {gold_s.lower()}
    return 1.0 if named <= gold_list else 0.0


def _score_user(cand: str, gold: Any) -> float | None:
    """Single-committed-user-id scoring; ``None`` -> caller falls back."""
    try:
        gold_id = int(str(gold).strip())
    except Exception:
        return None
    # "45,191" is one id, not two.
    ids = {int(n) for n in re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d)", "", cand))}
    if len(ids) != 1:
        return 0.0
    return 1.0 if ids.pop() == gold_id else 0.0


def _synth_score(datapoint: dict, output: str) -> float:
    answer = str(datapoint.get("answer", ""))
    try:
        if "datetime" in answer:
            gold: Any = datetime.strptime(answer, "[datetime.date(%Y, %m, %d)]")
        else:
            gold = ast.literal_eval(answer)[0]
    except Exception:
        gold = answer

    gold_s = str(gold)
    cand = _extract_final_answer(output)
    if not cand:
        return 0.0

    # An exact (case-insensitive) match always scores.
    if cand == gold_s or cand.lower() == gold_s.lower():
        return 1.0

    atype = datapoint.get("answer_type", "")
    if atype == "ANSWER_TYPE.NUMERIC":
        # Exact integer match on the first number of the final answer; no partial credit.
        nums = re.findall(r"-?\d+", cand)
        try:
            return 1.0 if nums and int(nums[0]) == int(gold) else 0.0
        except Exception:
            return 0.0
    if atype == "ANSWER_TYPE.DATE":
        try:
            return 1.0 if dateutil.parser.parse(cand) == gold else 0.0
        except Exception:
            return 0.0

    # Comparison gold: the last comparison phrase in the final answer must be the gold phrase.
    if gold_s.lower() in [p.lower() for p in COMPARISON_PHRASES]:
        return 1.0 if _find_comparison_phrase(cand) == gold_s.lower() else 0.0

    if atype == "ANSWER_TYPE.LABEL":
        scored = _score_label(datapoint, cand, gold_s)
        if scored is not None:
            return scored
    elif atype == "ANSWER_TYPE.USER":
        scored = _score_user(cand, gold)
        if scored is not None:
            return scored

    # Fallback (other answer types, unknown label set, non-integer user gold): containment in the final answer.
    return 1.0 if gold_s.lower() in cand.lower() else 0.0


def score_answer(benchmark, grading, answer):
    if not answer:
        return 0.0
    if benchmark == "graphwalks":
        nodes = _to_nodes(answer)
        # Malformed output should not receive credit when the gold node set is empty.
        if not nodes and not re.search(
            r"(?:^|final answer:\s*)\[\s*\]\s*$", answer.strip(), re.I | re.M
        ):
            return 0.0
        return _f1_nodes(nodes, grading["nodes"])
    if benchmark == "oolong":
        return _synth_score(grading, answer)
    return _compute(grading["secondary_task"], grading["answers"], answer)


def _graphwalks(length):
    from datasets import load_dataset

    filename = GRAPH_SPLITS[length]
    revision = DATASET_REVISIONS["graphwalks"]
    data = load_dataset(
        "parquet",
        data_files=f"hf://datasets/openai/graphwalks@{revision}/{filename}",
        split="train",
        streaming=True,
    )
    for index, row in enumerate(data):
        context = row["prompt"]
        question = context.rsplit("Operation:", 1)[-1].strip()
        yield str(index), question, context, {"nodes": row["answer_nodes"]}


def load_oolong_rows(context_tokens, *, extra_columns=()):
    from datasets import load_dataset

    return load_dataset(
        "oolongbench/oolong-synth",
        revision=DATASET_REVISIONS["oolong"],
        split="validation",
        streaming=True,
        filters=[("dataset", "=", "trec_coarse"), ("context_len", "=", context_tokens)],
        columns=[
            "id",
            "dataset",
            "context_len",
            "question",
            "answer",
            "answer_type",
            "context_window_text",
            *extra_columns,
        ],
    )


def _oolong(length, *, context_tokens=None):
    tokens = context_tokens or (32768 if length == "short" else 262144)
    for row in load_oolong_rows(tokens):
        grading = {
            key: row[key] for key in ("answer", "answer_type", "dataset", "question")
        }
        yield str(row["id"]), row["question"], row["context_window_text"], grading


def _longbenchpro(length):
    from datasets import load_dataset

    data = load_dataset(
        "caskcsg/LongBench-Pro",
        revision=DATASET_REVISIONS["longbenchpro"],
        split="test",
        streaming=True,
    )
    tokens = "32k" if length == "short" else "256k"
    for row in data:
        task = row["secondary_task"]
        if (
            row["language"] == "English"
            and row["token_length"] == tokens
            and not task.startswith("T4.")
        ):
            grading = {"secondary_task": task, "answers": row["answer"]}
            yield row["id"], row["question_nonthinking"], row["context"], grading


def is_training_context(context):
    """Keep all questions about the same context in the same partition."""
    return hashlib.sha256(context.encode()).digest()[0] < 204


def load_examples(
    benchmark, length, limit, seed, system_prompt, *, training=False, oolong_tokens=None
):
    from datasets import Dataset

    loaders = {
        "graphwalks": _graphwalks,
        "oolong": _oolong,
        "longbenchpro": _longbenchpro,
    }
    # Reservoir sampling keeps only the selected long contexts in memory.
    generator = random.Random(seed)
    selected = []
    pool = (
        _oolong(length, context_tokens=oolong_tokens)
        if benchmark == "oolong" and oolong_tokens is not None
        else loaders[benchmark](length)
    )
    if length == "short":
        # Use the context rather than its row ID so repeated questions about the
        # same input go to the same partition.
        pool = (
            example for example in pool if is_training_context(example[2]) == training
        )
    for index, example in enumerate(pool):
        if index < limit:
            selected.append(example)
        elif (position := generator.randrange(index + 1)) < limit:
            selected[position] = example
    if not selected:
        raise ValueError(f"No examples found for {benchmark} at {length} length.")
    generator.shuffle(selected)
    return Dataset.from_list(
        [
            {
                "example_id": f"{benchmark}/{length}/{key}",
                "question": question,
                "context_text": context,
                # Each benchmark has a different grading schema. Store it as opaque JSON.
                "grading_json": json.dumps(grading),
                "prompt": [
                    {
                        "role": "system",
                        "content": f"{system_prompt}\n\n{INSTRUCTIONS[benchmark]}",
                    },
                    {"role": "user", "content": question},
                ],
            }
            for key, question, context, grading in selected
        ]
    )
