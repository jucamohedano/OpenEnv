"""Replay an archived root trajectory in OpenEnv and emit native SFT turns."""

import ast
import json
import re
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

from collect_teacher import TOOL
from prepare_sft import training_rows
from repl_env import LocalREPLEnv
from repl_env.managed_children import ManagedChildConfig
from repl_env.recursive_controller import create_server_recursive_controller
from repl_grpo import children_disabled, MANAGED_PROMPT, MAX_TURNS, ROOT_PROMPT


CODE = re.compile(r"```(?:repl|python)\s*\n(.*?)```", re.S | re.I)


@dataclass
class SourceTask:
    """An upstream adapter supplies the original input, group, prompt, and scorer."""

    context: str | list[str]
    context_group: str
    prompt: str
    score: Callable[[str], float]
    prompt_limit: int | None = None
    # Upstream exposes context_0 as well as context for a string input.
    expose_context_items: bool = False


class Rejected(ValueError):
    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason = reason


class RecordedReplies:
    def __init__(self, records, prompt_limit):
        self.by_prompt = defaultdict(deque)
        for record in records:
            if not isinstance(record.get("prompt"), str) or not isinstance(
                record.get("response"), str
            ):
                raise Rejected("invalid_archived_reply")
            self.by_prompt[record["prompt"]].append(record["response"])
        self.prompt_limit = prompt_limit
        self.used = 0
        self.missing = 0
        self.prefix_matches = 0

    def query(self, prompt, model=None):
        replies = self.by_prompt.get(prompt)
        if not replies and self.prompt_limit and len(prompt) > self.prompt_limit:
            prefix = self.by_prompt.get(prompt[: self.prompt_limit])
            if prefix and len(set(prefix)) == 1:
                replies = prefix
                self.prefix_matches += 1
        if not replies:
            self.missing += 1
            raise RuntimeError("No unambiguous archived response for this request.")
        self.used += 1
        return replies.popleft()

    def batch(self, prompts, model=None):
        return [self.query(prompt, model) for prompt in prompts]


class CompatiblePython(ast.NodeTransformer):
    def __init__(self):
        self.html_names = set()

    def visit_Import(self, node):
        names = []
        for alias in node.names:
            if alias.name == "html":
                self.html_names.add(alias.asname or alias.name)
            else:
                names.append(alias)
        return ast.Import(names=names) if names else None

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in self.html_names
            and node.attr == "unescape"
        ):
            return ast.Name(id="decode_table_html", ctx=ast.Load())
        return node

    def visit_Try(self, node):
        self.generic_visit(node)
        if node.body and isinstance(node.body[-1], ast.Break) and not node.orelse:
            # Keep loop control outside the exception handler in the REPL.
            node.orelse = [node.body.pop()]
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        first = node.test.values[0] if isinstance(node.test, ast.BoolOp) else node.test
        if not isinstance(first, ast.NamedExpr):
            return node
        name = ast.Name(id=first.target.id, ctx=ast.Load())
        if isinstance(node.test, ast.BoolOp):
            node.test.values[0] = name
        else:
            node.test = name
        return [ast.Assign(targets=[first.target], value=first.value), node]

    def _rewrite_comprehension(self, node):
        self.generic_visit(node)
        generators = []
        for source in node.generators:
            passthrough = ast.comprehension(
                target=source.target, iter=source.iter, ifs=[], is_async=source.is_async
            )
            generators.append(passthrough)
            for condition in source.ifs:
                test = (
                    condition.values[0]
                    if isinstance(condition, ast.BoolOp)
                    else condition
                )
                if isinstance(test, ast.NamedExpr):
                    passthrough = ast.comprehension(
                        target=test.target,
                        iter=ast.List(elts=[test.value], ctx=ast.Load()),
                        ifs=[],
                        is_async=0,
                    )
                    generators.append(passthrough)
                    name = ast.Name(id=test.target.id, ctx=ast.Load())
                    if isinstance(condition, ast.BoolOp):
                        condition.values[0] = name
                    else:
                        condition = name
                passthrough.ifs.append(condition)
        if isinstance(node, ast.DictComp) and isinstance(node.value, ast.IfExp):
            test = node.value.test
            if isinstance(test, ast.NamedExpr):
                generators.append(
                    ast.comprehension(
                        target=test.target,
                        iter=ast.List(elts=[test.value], ctx=ast.Load()),
                        ifs=[],
                        is_async=0,
                    )
                )
                node.value.test = ast.Name(id=test.target.id, ctx=ast.Load())
        node.generators = generators
        return node

    visit_DictComp = _rewrite_comprehension
    visit_ListComp = _rewrite_comprehension
    visit_SetComp = _rewrite_comprehension

    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            node.args = [
                arg.args[0]
                if isinstance(arg, ast.Call)
                and isinstance(arg.func, ast.Name)
                and arg.func.id == "repr"
                and len(arg.args) == 1
                and not arg.keywords
                else arg
                for arg in node.args
            ]
        name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
        )
        if name in {
            "Counter",
            "sum",
            "max",
            "min",
            "fromkeys",
            "join",
            "set",
            "list",
            "sorted",
        }:
            node.args = [
                ast.ListComp(elt=arg.elt, generators=arg.generators)
                if isinstance(arg, ast.GeneratorExp) and len(arg.generators) > 1
                else arg
                for arg in node.args
            ]
        return node


def _managed_repl(recorded):
    handles = {}

    def spawn(prompt, model=None):
        handle = f"replay-child-{len(handles) + 1}"
        handles[handle] = recorded.query(prompt, model)
        return handle

    controller = create_server_recursive_controller(
        recorded.query,
        max_depth=2,
        max_iterations=4,
        managed_children=ManagedChildConfig(chat_factory=children_disabled),
    )
    controller.llm_query_fn = recorded.query
    controller.llm_batch_fn = recorded.batch
    controller.children.spawn = spawn
    controller.children.wait = lambda handle, timeout_s=30: handles[handle]
    return LocalREPLEnv(recursive_controller=controller, max_output_length=3000)


def _first_batch(tree):
    for index, node in enumerate(tree.body):
        call = node.value if isinstance(node, ast.Assign) else None
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "llm_query_batched"
            and len(call.args) == 1
            and not call.keywords
        ):
            return index, call.args[0]
    return None


def _source_actions(row):
    python = CompatiblePython()
    decoder_added = False
    for turn, message in enumerate(
        (m for m in row["messages"] if m["role"] == "assistant"), start=1
    ):
        blocks = CODE.findall(message.get("content") or "")
        for block in blocks:
            tree = python.visit(ast.parse(block))
            if python.html_names and not decoder_added:
                equivalent = ast.parse(
                    "def decode_table_html(text):\n"
                    "    for entity, value in {'&nbsp;': '\\xa0', '&#160;': '\\xa0', "
                    "'&lt;': '<', '&gt;': '>', '&quot;': chr(34), "
                    "'&#39;': chr(39), '&apos;': chr(39), '&amp;': '&'}.items():\n"
                    "        text = text.replace(entity, value)\n"
                    "    return text\n"
                )
                tree.body[:0] = equivalent.body
                decoder_added = True
            yield turn, ast.fix_missing_locations(tree)


def _same_answer(actual, expected):
    if actual == expected:
        return True
    if not (actual.startswith(("[", "{")) and expected.startswith(("[", "{"))):
        return False
    try:
        return ast.literal_eval(actual) == ast.literal_eval(expected)
    except (SyntaxError, ValueError, RecursionError):
        return False


def _replay(row, task, *, managed):
    records = row.get("subcalls") or []
    if row.get("n_sub_calls", len(records)) != len(records):
        raise Rejected("missing_archived_replies")
    if managed and not records:
        raise Rejected("no_parallel_batch")
    recorded = RecordedReplies(records, task.prompt_limit)
    repl = (
        _managed_repl(recorded)
        if managed
        else LocalREPLEnv(
            llm_query_fn=recorded.query,
            llm_batch_fn=recorded.batch,
            max_output_length=3000,
        )
    )
    user_prompt = task.prompt
    input_context = task.context
    setup = "answer = {'content': None, 'ready': False}\n"
    if isinstance(input_context, list):
        input_context = json.dumps(input_context, ensure_ascii=False)
        user_prompt += "\nThe context is a JSON-encoded list of text segments. Decode it with json.loads."
        setup += "import json\ncontext = json.loads(context)\n"
    if task.expose_context_items and isinstance(task.context, str):
        setup += "context_0 = context\n"
    instructions = (
        f"{ROOT_PROMPT}\n{MANAGED_PROMPT}\n"
        "Use llm_query or llm_query_batched for direct semantic subcalls."
    )
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user_prompt},
    ]
    actions = []
    source_turns = []
    converted = False

    def execute(code, source_turn):
        if len(actions) + 1 >= MAX_TURNS:
            raise Rejected("turn_limit")
        if not actions:
            code = setup + code
        step = repl.execute(code)
        result = step.observation.result
        if not result.success:
            detail = result.exception or result.stderr or ""
            raise Rejected(
                "missing_child_reply" if recorded.missing else "repl_error",
                detail[:400],
            )
        observation = (
            "Answer submitted."
            if step.done
            else (result.stdout.strip() or "No output.")
        )
        call_id = f"call_{len(actions) + 1}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "execute_code",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_id, "content": observation},
            ]
        )
        actions.append({"code": code, "observation": observation})
        source_turns.append(source_turn)
        return step.done, observation

    with repl:
        repl.reset(
            context=input_context, task_prompt=user_prompt, max_iterations=MAX_TURNS
        )
        for source_turn, tree in _source_actions(row):
            batch = _first_batch(tree) if managed and not converted else None
            if batch is not None:
                index, prompts = batch
                before = ast.unparse(
                    ast.Module(body=tree.body[:index], type_ignores=[])
                )
                _, stdout = execute(
                    before
                    + "\nchild_prompts = "
                    + ast.unparse(prompts)
                    + "\nchild_replies = []\nprint('Reader batches:', len(child_prompts))",
                    source_turn,
                )
                size = int(
                    stdout.rsplit("Reader batches:", 1)[1].splitlines()[0].strip()
                )
                for start in range(0, size, 4):
                    execute(
                        "child_handles = [rlm_query(p, blocking=False) for p in "
                        f"child_prompts[{start}:{start + 4}]]",
                        source_turn,
                    )
                    execute(
                        "child_replies.extend([rlm_wait(h, timeout_s=12) for h in child_handles])",
                        source_turn,
                    )
                tree.body[index].value = ast.Name(id="child_replies", ctx=ast.Load())
                tree.body = tree.body[index:]
                converted = size > 0
            code = ast.unparse(tree)
            if re.search(r"\banswer\[['\"]ready['\"]\]", code):
                code += "\nif answer['ready']:\n    final_answer = answer['content']\n    print(FINAL_VAR('final_answer'))"
            done, _ = execute(code, source_turn)
            if done:
                answer = repl.state().final_answer
                break
        else:
            raise Rejected("no_final_answer")

    if recorded.missing or recorded.used != len(records):
        raise Rejected("archive_calls_diverged")
    if managed and not converted:
        raise Rejected("no_parallel_batch")
    actual = str(answer).strip()
    score = float(task.score(actual))
    published = row.get("final_answer")
    if (
        score <= 0
        or score + 1e-6 < float(row.get("reward") or 0)
        or (published is not None and not _same_answer(actual, str(published).strip()))
    ):
        raise Rejected("answer_mismatch")
    trace = {
        "messages": messages,
        "turns": actions,
        "tools": [TOOL],
        "student_system_prompt": None,
    }
    prefix = int(row.get("train_from_turn") or -1)
    rows = [
        item
        for item, turn in zip(training_rows(trace), source_turns, strict=True)
        if prefix <= 1 or turn >= prefix
    ]
    if not rows:
        raise Rejected("no_trainable_turns")
    return {
        "context_group": task.context_group,
        "context_sha256": sha256(input_context.encode()).hexdigest(),
        "protocol": "archived_managed" if managed else "archived_direct",
        "tool_steps": len(actions),
        "matched_child_replies": recorded.used,
        "prefix_matched_prompts": recorded.prefix_matches,
        "answer": actual,
        "verified_against": "answer_and_score"
        if published is not None
        else "published_score",
        "rows": rows,
    }


def convert(row, task, *, prefer_managed=True):
    """Try managed fan-out first when the source can be reproduced that way."""
    if prefer_managed and row.get("subcalls"):
        try:
            return _replay(row, task, managed=True)
        except Rejected as error:
            fallback = error.reason
    else:
        fallback = None
    result = _replay(row, task, managed=False)
    if fallback:
        result["managed_conversion_skip"] = fallback
    return result
