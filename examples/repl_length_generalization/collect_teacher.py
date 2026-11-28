# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "datasets",
#   "openai>=2,<3",
#   "openenv==0.14.0",
#   "openenv-repl @ git+https://github.com/openenv/OpenEnv.git@3659dc73eb8114724209e642eee749cd94348ce3#subdirectory=envs/repl_env",
#   "python-dateutil",
# ]
# ///
"""Collect Qwen3.8-27B teacher rollouts with real managed children on OOLONG."""

import argparse
import ast
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from benchmarks import DATASET_REVISIONS, INSTRUCTIONS
from repl_grpo import (
    BASE_MODEL,
    BenchmarkREPL,
    ChildServer,
    MANAGED_PROMPT,
    ROOT_PROMPT,
)
from synthetic_teacher_tasks import make_synthetic_teacher_tasks
from teacher_data import label_coverage, load_teacher_tasks, normalize_child_reply


TEACHER_MODEL = "Qwen/Qwen3.8-27B"
PILOT_TURNS = 22
REVIEW_TURNS = 28
PILOT_EPISODE_TIMEOUT_S = 180
PILOT_CHILD_TIMEOUT_S = 90
TOOL = {
    "type": "function",
    "function": {
        "name": "execute_code",
        "description": "Execute Python in the persistent REPL.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source to execute. Use context to access the benchmark input.",
                }
            },
            "required": ["code"],
            "additionalProperties": False,
        },
    },
}
TOOL_CHOICE = {"type": "function", "function": {"name": "execute_code"}}
TEACHER_HINT = """When delegating semantic classification, send at most 16 rows
per child with stable row IDs (zero-based index among lines starting with Date:).
Preserve those IDs across batches, including in the child's result.
Ask the child to return a JSON object mapping each row ID to a label code:
NUM numeric value, ENT entity, LOC location, DESC description and abstract
concept, ABBR abbreviation, HUM human being. Pass only that batch in the prompt.
Launch up to four at a time with rlm_query(prompt, blocking=False).

Use rlm_status(handle) to inspect progress. For a running child, use
rlm_wait(handle, timeout_s=8), with at most one blocking wait per execute_code call.
A wait timeout can leave the child running. Check other handles before waiting
again. A failed child, empty reply, or invalid reply requires a new handle for
just that batch, even if its worker status is completed. Put the returned value
in a variable in the same tool call as rlm_wait,
then parse that variable with json.loads. Use the parsed variables directly for
aggregation. Print only coverage counts or short diagnostics for your next turn.
An empty reply or invalid JSON leaves a batch missing. Retry that batch and check
coverage before submitting.
"""
GUIDED_HINT = """This rollout is a demonstration of managed delegation. Launch
at least one child with blocking=False, prepare another batch or the aggregation
while it runs, and call rlm_wait in a later tool turn. Use the returned labels to
compute your final answer. You choose the batches and write the code.
"""
SYNTHETIC_HINT = """The context is already a Python string. Extract the lines
beginning with Date: and assign global zero-based row IDs. In your first tool
turn, build batches of up to six rows and start each with
rlm_query(batch_prompt, blocking=False). Give each child its rows and ask for
a JSON map from the original row IDs to NUM, ENT, LOC, DESC, ABBR, or HUM.

In later turns, use rlm_wait(handle, timeout_s=12) and store each reply in a
variable. If a child is still running, collect another batch and try again.
Parse the replies with json.loads and merge them in Python. Check that the map
covers the expected row IDs. In the final tool call, compute the requested
answer from the parsed replies and any subtotal the question asks you to add.
Store it in a variable and submit it with print(FINAL_VAR("answer")). Keep
the calculated values in REPL variables through the final tool call.
"""
SYNTHETIC_WORK_HINT = """This question has independent classification and
arithmetic work. Send only Date lines to the children. Once they are launched,
use a separate execute_code turn before any rlm_wait to sum the points on
approved Credit lines. Store the subtotal and show it with
print("Approved subtotal:", subtotal). Then collect the replies and add the
stored subtotal to the computed category count in your final answer.
"""
GROUNDED_FINAL_HINT = """Your proposed final tool call assigns or submits a
literal answer. Write a new execute_code call that computes answer from the
parsed child label maps already in the REPL, adding the stored subtotal if
the question asks for it. In that same code call, submit it with
print(FINAL_VAR("answer")). Use the variables and arithmetic, including when
you already know what number the calculation should produce.
"""
REVIEW_HINT = """Use a first labeling pass and one focused review.
1. The context variable is already a Python string. Start by assigning IDs to
   the lines that begin with Date: and building batches of up to seven rows.
   Print only the batch sizes.
2. Launch only the first four batches, for example iterate over prompts[:4].
   Keep every handle in a REPL variable. Collect one completed reply before
   launching a replacement batch. Keep the remaining handles and collect their
   replies as well.
3. Merge the first-pass replies into a label dictionary. Print a coverage
   count and the provisional count for the question. Inspect the row text
   around the label boundary. For an entity count, check predicted entities
   that could be people, places, or definitions, and possible entities that
   were assigned another label.
4. Ask a new child to independently reclassify up to seven questionable rows.
   Begin that request with "Review answer type". Give it those row IDs and
   texts without the first-pass labels. Ask it to distinguish the target
   answer type from the closest alternative using the same six-label JSON map.
5. In the next turn, call rlm_wait on the review handle and parse its reply.
   Compare its labels with the original labels, apply corrections supported by
   the row text, and print the number changed. Submit the count from the
   resulting dictionary.
Keep REPL output short. If a wait times out, work with the other available
batches before waiting again. Submit the best computed count if time is short.
"""
PILOT_CHILD_PROMPT = """The delegated question and its rows are already in your
REPL variable context and in your task message. Inspect them with one short
fenced repl block, for example print(context[:800]). Then answer in a fenced
repl block using print(FINAL(value)). Write only the code needed to submit the
requested counts or labels. Copying the input questions into your Python code
wastes your output budget. Return compact results, in the requested row order,
and finish as soon as the requested result is ready.
"""
REVIEW_CHILD_PROMPT = """The delegated rows and instructions are in your task
message. Classify each row by the type of answer it requests.
- HUM is a person or fictional character.
- LOC is a place.
- NUM is a number, date, or measurement.
- ABBR is an abbreviation or its expansion.
- DESC is a definition or explanation.
- ENT is a thing, organization, animal, food, or a list of things.
For "What is X?", distinguish a request for a definition from a clue asking
you to name a thing.

Submit directly in one fenced repl block using print(FINAL(value)). For example:
```repl
print(FINAL('{"41":"LOC","42":"ENT"}'))
```
Use only the requested row IDs and exact label codes. The example IDs and labels
illustrate the format. Do not print the input or a draft map first.
"""


def record_child_calls(events):
    def configure(children, turn_index):
        def observe(operation, method):
            def call(*args, **kwargs):
                event = {
                    "operation": operation,
                    "turn": turn_index(),
                    "args": list(args),
                    "kwargs": kwargs,
                }
                events.append(event)
                try:
                    result = method(*args, **kwargs)
                    if operation == "result":
                        event["raw_reply"] = result
                        result = normalize_child_reply(result)
                    event["result"] = result
                except (RuntimeError, TimeoutError, ValueError, KeyError) as error:
                    event["error"] = {
                        "type": type(error).__name__,
                        "message": str(error),
                    }
                    raise
                return event["result"]

            return call

        for operation in ("spawn", "wait", "status", "result"):
            setattr(
                children, operation, observe(operation, getattr(children, operation))
            )

    return configure


def _execute_tool(episode, call):
    function = call["function"]
    if function["name"] != "execute_code":
        return "Unknown tool. Use execute_code."
    try:
        arguments = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return "Pass a JSON object with a string code field."
    if not isinstance(arguments, dict) or not isinstance(arguments.get("code"), str):
        return "Pass a JSON object with a string code field."
    return episode.execute_code(arguments["code"])


def _tool_calls(reply):
    return [
        {
            "id": call.id,
            "type": "function",
            "function": call.function.model_dump(),
        }
        for call in reply.choices[0].message.tool_calls or []
    ]


def _submits_literal(calls):
    if len(calls) != 1 or calls[0]["function"]["name"] != "execute_code":
        return False
    try:
        statements = ast.parse(
            json.loads(calls[0]["function"]["arguments"])["code"]
        ).body
    except (SyntaxError, KeyError, TypeError, ValueError):
        return False
    literals = set()
    for statement in statements:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name):
                    if isinstance(statement.value, ast.Constant):
                        literals.add(target.id)
                    else:
                        literals.discard(target.id)
        if not isinstance(statement, ast.Expr):
            continue
        for node in ast.walk(statement.value):
            if (
                not isinstance(node, ast.Call)
                or not isinstance(node.func, ast.Name)
                or len(node.args) != 1
            ):
                continue
            value = node.args[0]
            if node.func.id == "FINAL" and (
                isinstance(value, ast.Constant)
                or isinstance(value, ast.Name)
                and value.id in literals
            ):
                return True
            if (
                node.func.id == "FINAL_VAR"
                and isinstance(value, ast.Constant)
                and isinstance(value.value, str)
            ):
                if value.value in literals:
                    return True
    return False


def collect_episode(client, model, row, child_server, *, mode="ordinary"):
    from openai import APIError, APIStatusError

    records = []
    events = []
    child_prompt = (
        REVIEW_CHILD_PROMPT if mode in {"review", "synthetic"} else PILOT_CHILD_PROMPT
    )
    max_turns = REVIEW_TURNS if mode == "review" else PILOT_TURNS
    episode = BenchmarkREPL(
        "oolong",
        child_server,
        records,
        max_turns=max_turns,
        child_prompt=child_prompt,
        child_timeout_s=PILOT_CHILD_TIMEOUT_S,
        configure_children=record_child_calls(events),
    )
    messages = [dict(message) for message in row["prompt"]]
    student_system_prompt = (
        messages[0]["content"] if messages[0]["role"] == "system" else None
    )
    if mode in {"guided", "review"} and messages[0]["role"] == "system":
        messages[0]["content"] += "\n\n" + GUIDED_HINT
        if mode == "review":
            messages[0]["content"] += "\n\n" + REVIEW_HINT
    if mode == "synthetic":
        messages[0]["content"] += "\n\n" + SYNTHETIC_HINT
        if row.get("local_work"):
            messages[0]["content"] += "\n\n" + SYNTHETIC_WORK_HINT
    generations = []
    discarded_literal_proposal = None
    teacher_error = None
    stop_reason = "tool_turn_limit"
    started = monotonic()

    def propose(history):
        return client.chat.completions.create(
            model=model,
            messages=history,
            tools=[TOOL],
            tool_choice=TOOL_CHOICE,
            temperature=0.2,
            max_tokens=512,
            timeout=PILOT_EPISODE_TIMEOUT_S - (monotonic() - started),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    try:
        episode.reset(**row)
        for _ in range(max_turns):
            remaining = PILOT_EPISODE_TIMEOUT_S - (monotonic() - started)
            if remaining <= 0:
                stop_reason = "episode_timeout"
                break
            try:
                reply = propose(messages)
                calls = _tool_calls(reply)
                if (
                    mode == "synthetic"
                    and discarded_literal_proposal is None
                    and _submits_literal(calls)
                ):
                    discarded_literal_proposal = {
                        "tool_calls": calls,
                        "usage": reply.usage.model_dump() if reply.usage else None,
                    }
                    if monotonic() - started >= PILOT_EPISODE_TIMEOUT_S:
                        stop_reason = "episode_timeout"
                        break
                    reminder = {
                        **messages[0],
                        "content": messages[0]["content"]
                        + "\n\n"
                        + GROUNDED_FINAL_HINT,
                    }
                    reply = propose([reminder, *messages[1:]])
                    calls = _tool_calls(reply)
            except APIError as error:
                stop_reason = f"teacher_api_error:{type(error).__name__}"
                key = os.environ.get("TEACHER_API_KEY") or "unused"
                teacher_error = {
                    "type": type(error).__name__,
                    "status": error.status_code
                    if isinstance(error, APIStatusError)
                    else None,
                    "message": error.message.replace(key, "[redacted]")[:500],
                }
                break
            choice = reply.choices[0]
            message = choice.message
            assistant = {"role": "assistant", "content": message.content or ""}
            if calls:
                assistant["tool_calls"] = calls
            messages.append(assistant)
            generations.append(
                {
                    "finish_reason": choice.finish_reason,
                    "usage": reply.usage.model_dump() if reply.usage else None,
                }
            )
            if not calls:
                stop_reason = choice.finish_reason or "no_tool_call"
                break
            for call in calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": _execute_tool(episode, call),
                    }
                )
            if episode._done:
                stop_reason = "repl_finished"
                break
        episode.get_reward()
    finally:
        episode._close()

    return {
        **records[0],
        "teacher_model": model,
        "child_model": child_server.model,
        "dataset_revision": row.get("dataset_revision", DATASET_REVISIONS["oolong"]),
        "mode": mode,
        "student_system_prompt": student_system_prompt,
        "child_system_prompt": child_prompt,
        "stop_reason": stop_reason,
        "teacher_error": teacher_error,
        "wall_seconds": round(monotonic() - started, 3),
        "messages": messages,
        "tools": [TOOL],
        "teacher_generations": generations,
        "discarded_literal_proposal": discarded_literal_proposal,
        "managed_events": events,
        "label_audit": label_coverage(events, row.get("gold_labels", {})),
        "replay_input": {
            key: row[key]
            for key in ("example_id", "question", "context_text", "grading_json")
        },
        "context_window_id": row.get("context_window_id"),
        "local_work": row.get("local_work"),
        "child_calls": [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(child_server.trace_dir.glob("*.json"))
        ],
    }


def wait_for_server(client):
    from openai import APIConnectionError, APITimeoutError

    deadline = monotonic() + 300
    while True:
        try:
            client.with_options(timeout=5).models.list()
            return
        except (APIConnectionError, APITimeoutError):
            if monotonic() >= deadline:
                raise
            sleep(5)


def warm_models(teacher, child, teacher_model, child_model):
    """Exercise cold generation before timing scored episodes."""
    settings = {"chat_template_kwargs": {"enable_thinking": False}}
    child.chat.completions.create(
        model=child_model,
        messages=[{"role": "user", "content": "Return the number 1."}],
        temperature=0,
        max_tokens=16,
        extra_body=settings,
    )
    reply = teacher.chat.completions.create(
        model=teacher_model,
        messages=[{"role": "user", "content": "Call execute_code with print(1)."}],
        tools=[TOOL],
        tool_choice=TOOL_CHOICE,
        temperature=0,
        max_tokens=128,
        extra_body=settings,
    )
    if not reply.choices[0].message.tool_calls:
        raise RuntimeError("The teacher warm-up did not return a structured tool call.")


def main():
    from openai import OpenAI

    prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-model", default=TEACHER_MODEL)
    parser.add_argument("--child-model", default=BASE_MODEL)
    parser.add_argument(
        "--teacher-url",
        default=f"http://{prefix}teacher:8000/v1"
        if prefix
        else "http://127.0.0.1:8000/v1",
    )
    parser.add_argument(
        "--child-url",
        default=f"http://{prefix}child:8001/v1"
        if prefix
        else "http://127.0.0.1:8001/v1",
    )
    parser.add_argument("--questions", type=int, default=2)
    parser.add_argument(
        "--context-tokens", type=int, choices=(2048, 4096, 8192), default=2048
    )
    parser.add_argument(
        "--mode",
        choices=("paired", "ordinary", "guided", "review", "synthetic"),
        default="paired",
    )
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument(
        "--parallel", type=int, default=1, help="Concurrent root rollouts."
    )
    parser.add_argument(
        "--interleaved",
        type=int,
        default=0,
        help="Number of synthetic tasks with local work scheduled before the wait.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.questions < 1:
        parser.error("--questions must be positive")
    if args.parallel < 1:
        parser.error("--parallel must be positive")
    if not 0 <= args.interleaved <= args.questions or (
        args.interleaved and args.mode != "synthetic"
    ):
        parser.error(
            "--interleaved must be between zero and --questions in synthetic mode"
        )
    if args.output.exists():
        parser.error("--output already exists; choose a fresh trace directory")

    if args.mode == "synthetic":
        student_prompt = f"{ROOT_PROMPT}\n{MANAGED_PROMPT}\n\n{INSTRUCTIONS['oolong']}"
        questions = make_synthetic_teacher_tasks(
            args.questions, args.seed, student_prompt, interleaved=args.interleaved
        )
        if args.parallel > 1:
            Random(args.seed).shuffle(questions)
    else:
        questions = load_teacher_tasks(
            args.questions,
            args.seed,
            args.context_tokens,
            ROOT_PROMPT + "\n" + TEACHER_HINT,
        )
    if len(questions) != args.questions:
        raise RuntimeError(
            "The selected training partition contains fewer than the requested number of tasks."
        )

    args.output.mkdir(parents=True)
    with (
        OpenAI(
            base_url=args.teacher_url,
            api_key=os.environ.get("TEACHER_API_KEY", "unused"),
            timeout=180,
            max_retries=0,
        ) as teacher,
        OpenAI(
            base_url=args.child_url,
            api_key=os.environ.get("REPL_CHILD_API_KEY", "unused"),
            timeout=180,
            max_retries=0,
        ) as child,
    ):
        wait_for_server(child)
        wait_for_server(teacher)
        warm_models(teacher, child, args.teacher_model, args.child_model)
        print("Teacher and child warm-up requests passed.", flush=True)
        modes = ("guided", "ordinary") if args.mode == "paired" else (args.mode,)

        def collect(request):
            mode, row = request
            with TemporaryDirectory(prefix="teacher-child-trace-") as directory:
                child_server = ChildServer(
                    args.child_url, args.child_model, Path(directory)
                )
                trace = collect_episode(
                    teacher, args.teacher_model, row, child_server, mode=mode
                )
            if mode != "synthetic":
                trace["context_tokens"] = args.context_tokens
            key = trace["id"].rsplit("/", 1)[-1]
            path = args.output / f"{key}.{mode}.json"
            temporary = path.with_suffix(".partial")
            temporary.write_text(
                json.dumps(trace, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            temporary.replace(path)
            print(
                f"Saved {trace['id']} {mode} score={trace['score']:.2f} "
                f"launches={trace['child_launches']} labels={trace['label_audit']} "
                f"stop={trace['stop_reason']}",
                flush=True,
            )

        requests = ((mode, row) for mode in modes for row in questions)
        if args.parallel == 1:
            for request in requests:
                collect(request)
        else:
            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                for _ in pool.map(collect, requests):
                    pass


if __name__ == "__main__":
    main()
