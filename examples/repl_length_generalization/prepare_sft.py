# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "openenv==0.14.0",
#   "openenv-repl @ git+https://github.com/openenv/OpenEnv.git@3659dc73eb8114724209e642eee749cd94348ce3#subdirectory=envs/repl_env",
#   "python-dateutil",
# ]
# ///
"""Replay teacher rollouts and export one next-action SFT row per root turn."""

import argparse
import ast
import json
import re
from collections import deque
from pathlib import Path
from random import Random

from benchmarks import score_answer
from repl_grpo import BenchmarkREPL, children_disabled
from teacher_data import LABEL_CODES

FUNCTION_ADDRESS = re.compile(r"(<function \S+ at )0x[0-9a-f]+>")
SUBTOTAL_OBSERVATION = re.compile(
    r"^(?:approved )?(?:credit )?subtotal:?[^\S\n]+(\d+)[^\S\n]*$", re.I | re.M
)


def observations_match(observed, expected):
    # Separate REPL processes assign different addresses to the same callable.
    substitute = r"\g<1>0xaddress>"
    observed = FUNCTION_ADDRESS.sub(substitute, observed)
    expected = FUNCTION_ADDRESS.sub(substitute, expected)
    if observed == expected:
        return True
    # The worker can render its allowed imports in a different order.
    marker = "Authorized imports are:"
    if marker in observed and marker in expected:
        return observed.split(marker)[0] == expected.split(marker)[0]

    actual_lines, expected_lines = observed.split("\n"), expected.split("\n")
    if len(actual_lines) != len(expected_lines):
        return False
    for actual, wanted in zip(actual_lines, expected_lines, strict=True):
        if actual == wanted:
            continue
        if not (actual.startswith("{") and wanted.startswith("{")):
            return False
        try:
            actual, wanted = ast.literal_eval(actual), ast.literal_eval(wanted)
        except (ValueError, SyntaxError, RecursionError):
            return False
        if not (
            isinstance(actual, set) and isinstance(wanted, set) and actual == wanted
        ):
            return False
    return True


def event_handle(event):
    return event["args"][0] if event["args"] else event["kwargs"]["handle"]


class RecordedChildren:
    """Serve only the child calls recorded in a single rollout, in order."""

    def __init__(self, events, replacement=None, replacement_handle=None):
        self.events = deque(events)
        self.replacement = replacement
        self.replacement_handle = replacement_handle
        self.mismatch = False

    def __call__(self):
        return children_disabled

    def configure(self, children, turn_index):
        def recorded_call(operation):
            def call(*args, **kwargs):
                request = {
                    "operation": operation,
                    "turn": turn_index(),
                    "args": list(args),
                    "kwargs": kwargs,
                }
                if not self.events or any(
                    self.events[0][key] != value for key, value in request.items()
                ):
                    self.mismatch = True
                    raise RuntimeError("Child call differs from the recorded rollout.")
                event = self.events.popleft()
                # ManagedChildren.wait calls result() internally once the worker exits.
                if operation == "wait" and self.events:
                    nested = self.events[0]
                    if (
                        nested["operation"] == "result"
                        and nested["turn"] == event["turn"]
                        and event_handle(nested) == event_handle(event)
                        and nested.get("result") == event.get("result")
                        and nested.get("error") == event.get("error")
                    ):
                        self.events.popleft()
                if error := event.get("error"):
                    errors = {
                        "TimeoutError": TimeoutError,
                        "ValueError": ValueError,
                        "KeyError": KeyError,
                    }
                    raise errors.get(error["type"], RuntimeError)(error["message"])
                result = event["result"]
                if (
                    self.replacement
                    and operation in {"wait", "result"}
                    and (
                        self.replacement_handle is None
                        or event_handle(event) == self.replacement_handle
                    )
                ):
                    try:
                        labels = json.loads(result)
                    except (TypeError, ValueError):
                        return result
                    if (
                        isinstance(labels, dict)
                        and labels
                        and all(
                            label in LABEL_CODES.values() for label in labels.values()
                        )
                    ):
                        return json.dumps(dict.fromkeys(labels, self.replacement))
                return result

            return call

        for operation in ("spawn", "wait", "status", "result"):
            setattr(children, operation, recorded_call(operation))


def replay(trace, *, replacement=None, replacement_handle=None, context_text=None):
    recorded = RecordedChildren(
        trace["managed_events"], replacement, replacement_handle
    )
    results = []
    episode = BenchmarkREPL(
        "oolong",
        recorded,
        results,
        max_turns=max(32, len(trace["turns"]) + 1),
        configure_children=recorded.configure,
    )
    try:
        inputs = dict(trace["replay_input"])
        if context_text is not None:
            inputs["context_text"] = context_text
        episode.reset(**inputs)
        for turn in trace["turns"]:
            observed = episode.execute_code(turn["code"])
            if (
                replacement is None
                and context_text is None
                and not observations_match(observed, turn["observation"])
            ):
                return None
        episode.get_reward()
    finally:
        episode._close()
    return None if recorded.mismatch or recorded.events else results[0]


def completed_managed_wait(events):
    launches = {
        event["result"]: event["turn"]
        for event in events
        if event["operation"] == "spawn" and "result" in event
    }
    return any(
        event["operation"] == "wait"
        and "result" in event
        and launches.get(event_handle(event), event["turn"]) < event["turn"]
        for event in events
    )


def verified_interleaved_work(trace):
    work = trace["local_work"]
    events = trace["managed_events"]
    launched = min(
        e["turn"] for e in events if e["operation"] == "spawn" and "result" in e
    )
    waited = min(e["turn"] for e in events if e["operation"] == "wait")
    if waited <= launched + 1:
        return False

    context = trace["replay_input"]["context_text"]
    if context.splitlines().count(work["original_line"]) != 1:
        return False
    updated = context.replace(work["original_line"], work["replacement_line"], 1)
    modified = replay(trace, context_text=updated)
    if modified is None or modified["answer"] is None:
        return False
    grading = json.loads(trace["replay_input"]["grading_json"])
    (target,) = json.loads(grading["answer"])
    grading["answer"] = json.dumps([target + work["delta"]])
    if score_answer("oolong", grading, modified["answer"]) != 1.0:
        return False

    subtotal = str(work["subtotal"])
    changed_subtotal = str(work["subtotal"] + work["delta"])
    between = slice(launched + 1, waited)
    return any(
        subtotal in SUBTOTAL_OBSERVATION.findall(original["observation"])
        and changed_subtotal in SUBTOTAL_OBSERVATION.findall(altered["observation"])
        for original, altered in zip(
            trace["turns"][between], modified["turns"][between]
        )
    )


def training_rows(trace):
    """Normalize API arguments, verify tool reply IDs, and keep only root targets."""
    history = []
    rows = []
    code_index = 0
    pending = {}

    for raw in trace["messages"]:
        message = dict(raw)
        if raw["role"] == "system" and trace["student_system_prompt"] is not None:
            message["content"] = trace["student_system_prompt"]
        if raw["role"] == "assistant":
            if pending or not raw.get("tool_calls"):
                raise ValueError(
                    "Expected a root tool action after all previous replies."
                )
            calls = []
            for call in raw["tool_calls"]:
                function = call["function"]
                arguments = json.loads(function["arguments"])
                if (
                    function["name"] != "execute_code"
                    or not isinstance(arguments, dict)
                    or set(arguments) != {"code"}
                    or not isinstance(arguments["code"], str)
                    or not arguments["code"].strip()
                    or code_index >= len(trace["turns"])
                    or arguments["code"] != trace["turns"][code_index]["code"]
                ):
                    raise ValueError("Teacher action does not match executed Python.")
                if call["id"] in pending:
                    raise ValueError("Duplicate tool call ID.")
                pending[call["id"]] = trace["turns"][code_index]["observation"]
                calls.append({**call, "function": {**function, "arguments": arguments}})
                code_index += 1
            message["tool_calls"] = calls
            rows.append(
                {
                    "prompt": list(history),
                    "completion": [message],
                    "tools": trace["tools"],
                }
            )
        elif raw["role"] == "tool":
            if raw["tool_call_id"] not in pending:
                raise ValueError("Tool output has no matching root action.")
            if raw["content"] != pending.pop(raw["tool_call_id"]):
                raise ValueError(
                    "Tool output does not match the recorded REPL observation."
                )
        history.append(message)

    if pending or code_index != len(trace["turns"]) or not rows:
        raise ValueError("The rollout is missing root actions or tool observations.")
    return rows


def verify(trace):
    if not trace.get("managed_events") or not trace.get("child_calls"):
        return "no_live_child_trace", []
    if not completed_managed_wait(trace["managed_events"]):
        return "no_completed_background_wait", []
    if trace["label_audit"]["correct_rows"] == 0:
        return "no_correct_child_labels", []
    coverage = trace["label_audit"]
    if (
        trace.get("mode") == "synthetic"
        and coverage["labeled_rows"] != coverage["total_rows"]
    ):
        return "incomplete_child_labels", []
    if trace["score"] != 1.0 or trace["answer"] is None:
        return "incorrect_or_missing_final_answer", []
    try:
        rows = training_rows(trace)
    except (TypeError, ValueError):
        return "invalid_root_tool_format", []
    matched = replay(trace)
    if (
        matched is None
        or matched["answer"] != trace["answer"]
        or matched["score"] != 1.0
    ):
        return "replay_mismatch", []
    if trace.get("local_work") and not verified_interleaved_work(trace):
        return "interleaved_work_unverified", []
    # Keeping earlier replies intact preserves any review request built from them.
    completed_replies = dict.fromkeys(
        event_handle(event)
        for event in reversed(trace["managed_events"])
        if event["operation"] in {"wait", "result"} and "result" in event
    )
    handles = (
        (next(iter(completed_replies)), None) if len(completed_replies) > 1 else (None,)
    )
    for handle in handles:
        for replacement in LABEL_CODES.values():
            alternative = replay(
                trace, replacement=replacement, replacement_handle=handle
            )
            if (
                alternative is not None
                and alternative["score"] < 1.0
                and alternative["answer"] is not None
            ):
                return "accepted", rows
    return "child_effect_unverified", []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    paths = sorted(
        {
            path.resolve()
            for directory in args.traces
            for path in directory.glob("*.json")
        }
    )
    if not paths:
        parser.error("the trace directory contains no JSON episodes")
    accepted = {}
    audit = []
    seen = set()
    for path in paths:
        trace = json.loads(path.read_text(encoding="utf-8"))
        episode_key = (trace["id"], trace["mode"])
        if episode_key in seen:
            parser.error(f"duplicate episode {episode_key} in {path}")
        seen.add(episode_key)
        status, rows = verify(trace)
        audit.append(
            {
                "id": trace["id"],
                "mode": trace["mode"],
                "status": status,
                "context_window_id": trace.get("context_window_id"),
                "score": trace["score"],
                "label_audit": trace["label_audit"],
                "local_work_required": bool(trace.get("local_work")),
                "root_turns": len(rows),
            }
        )
        if rows:
            accepted.setdefault(trace["context_window_id"], []).extend(rows)

    groups = sorted(accepted, key=lambda group: (type(group).__name__, group))
    Random(47).shuffle(groups)
    validation = set(groups[: max(1, len(groups) // 5)]) if len(groups) >= 2 else set()
    args.output_dir.mkdir(parents=True)
    for split, selected in (
        ("train", set(groups) - validation),
        ("validation", validation),
    ):
        if selected:
            with (args.output_dir / f"{split}.jsonl").open(
                "x", encoding="utf-8"
            ) as stream:
                for group in sorted(
                    selected, key=lambda group: (type(group).__name__, group)
                ):
                    for row in accepted[group]:
                        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "episodes": audit,
        "accepted_context_windows": groups,
        "validation_context_windows": sorted(validation),
    }
    (args.output_dir / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
