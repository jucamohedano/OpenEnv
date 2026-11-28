# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "trl[vllm,peft]==1.18.0",
#   "transformers==5.24.1",
#   "vllm==0.29.0",
#   "openenv==0.14.0",
#   "openenv-repl @ git+https://github.com/openenv/OpenEnv.git@3659dc73eb8114724209e642eee749cd94348ce3#subdirectory=envs/repl_env",
#   "openai>=2,<3",
#   "pytrec-eval-terrier",
#   "python-dateutil",
#   "trackio",
#   "torchvision",
# ]
# ///
"""Train and evaluate a REPL agent on short and long contexts."""

import argparse
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import time_ns
from uuid import uuid4

from benchmarks import BENCHMARKS, DATASET_REVISIONS, load_examples, score_answer
from repl_env import LocalREPLEnv
from repl_env.managed_children import ManagedChildConfig
from repl_env.recursive_controller import create_server_recursive_controller
from teacher_data import normalize_child_reply
from terminal_grpo import load_grpo_trainer

BASE_MODEL = "Qwen/Qwen3.5-4B"
MAX_TURNS = 16
MAX_COMPLETION_LENGTH = 4096
CHILD_GENERATION_TOKENS = 2048
TEMPERATURE = 0.7
ROLLOUTS_PER_QUESTION = 4
COMPACT_OBSERVATION_TOKENS = 256
CHILDREN_PER_WAVE = 4
TEXT_LORA_TARGETS = (
    r".*\.language_model\.layers\.\d+\..*\."
    r"(?:q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_a|in_proj_b|in_proj_z|"
    r"out_proj|gate_proj|up_proj|down_proj)"
)

ROOT_PROMPT = """Use execute_code to inspect context in a persistent Python REPL.
The full input is stored in context. Examine its structure before reading a slice,
and use code to process as much of it as you need. Submit the requested final
answer with print(FINAL(value)) or print(FINAL_VAR("variable_name")), then
stop calling tools.
"""

MANAGED_PROMPT = """For subtasks needing a semantic judgment, give the child
a focused instruction and just the context slice it needs. For example:
    first = rlm_query(instruction + block_a, blocking=False)
    second = rlm_query(instruction + block_b, blocking=False)
Use a later tool call to collect child replies with rlm_wait(handle, timeout_s=30).
Keep child replies in variables and use Python to combine them.
"""

COMPACT_OOLONG_PROMPT = """Keep REPL output short. Print counts and at most two sample rows.
Keep the full rows, batches, and child replies in Python variables. Once you know
the input shape, move on to processing the rows. When delegating, launch at most
four children at a time. In the next tool call, wait on those handles and use the
replies to update your aggregate before launching the next group. If a wait times
out, wait on the same handle again before launching more work. Keep going until
you have the requested aggregate, then submit it with print(FINAL(answer)).
"""

BATCHED_OOLONG_PROMPT = """For a single subtask, use reply = rlm_query(prompt) to wait for its answer.
To keep working, use handle = rlm_query(prompt, blocking=False). After useful
REPL work, check rlm_status(handle). If it returns "completed", read the reply
with rlm_result(handle). If you need the reply before continuing, use
rlm_wait(handle). Keep at most four live children and collect outstanding
handles before starting a batch.

For several independent subtasks, use replies = rlm_query_batched(prompts).
It returns the child replies in order and processes up to four prompts at a time.
Keep the selected rows in order, then use oolong_row_batches(rows) to number
every selected row and make consecutive batches of up to twelve. For example:
    rows = [line for line in context.splitlines() if line.startswith("Date:")]
    prompts = ["Label these rows by ID:\\n" + "\\n".join(batch)
               for batch in oolong_row_batches(rows)]
    replies = rlm_query_batched(prompts)
    labels = oolong_collect_labels(replies, len(rows))
That last call checks that each selected row has exactly one label. Keep rows
so you can look up the original record with rows[int(row_id)]. The label codes
are NUM, ENT, LOC, DESC, ABBR, and HUM. Retry only the affected prompt if a reply
starts with Error:. Print counts and at most two sample rows. Compute the
requested answer from the labels and submit it with print(FINAL(value)).
"""

OOLONG_REPL_HELPERS = """
def oolong_row_batches(rows, batch_size=12):
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    numbered = [f"{i}: {row}" for i, row in enumerate(rows)]
    return [numbered[i:i + batch_size] for i in range(0, len(numbered), batch_size)]

def oolong_collect_labels(replies, row_count):
    import json
    labels = {}
    for reply in replies:
        if reply.startswith("Error:"):
            raise ValueError(reply)
        for row_id, label in json.loads(reply).items():
            if row_id in labels:
                raise ValueError(f"Duplicate label for row {row_id}.")
            if label not in ("NUM", "ENT", "LOC", "DESC", "ABBR", "HUM"):
                raise ValueError(f"Invalid label for row {row_id}: {label}.")
            labels[row_id] = label
    expected = {str(i) for i in range(row_count)}
    if set(labels) != expected:
        missing = sorted(expected - set(labels))
        extra = sorted(set(labels) - expected)
        raise ValueError(f"Incomplete row coverage. Missing: {missing[:8]}; extra: {extra[:8]}.")
    return labels
"""

BATCHED_CHILD_PROMPT = """Classify each numbered row in the task message by the kind of answer it requests.
NUM is a number, date, or measurement. ENT is a thing, organization, animal, or food.
LOC is a place. DESC is a definition or explanation. ABBR is an abbreviation or
its expansion. HUM is a person or fictional character.
Return all original row IDs exactly once in a JSON object with these label codes.
Submit in one fenced repl block by putting the JSON string inside FINAL, as in:
```repl
print(FINAL('{"41":"LOC","42":"HUM"}'))
```
The example IDs are illustrative. Classify the supplied rows and submit immediately.
"""

CHILD_LABEL = r'"[0-9]+":"(?:NUM|ENT|LOC|DESC|ABBR|HUM)"'
BATCHED_CHILD_REPLY = (
    rf"```repl\nprint\(FINAL\('\{{{CHILD_LABEL}(?:,{CHILD_LABEL})*\}}'\)\)\n```"
)

CHILD_PROMPT = """Carry out the task in your REPL variable context. Use a fenced
repl code block to inspect it. Submit the requested result with
print(FINAL(value)) or print(FINAL_VAR("variable_name")). Keep the result
compact and preserve row order when classifying a batch.
"""


@dataclass(frozen=True)
class ChildServer:
    url: str
    model: str
    trace_dir: Path | None = None
    reply_regex: str | None = None

    def __call__(self):
        """Create a client in the process that uses it."""
        from openai import OpenAI

        client = OpenAI(
            base_url=self.url,
            api_key=os.environ.get("REPL_CHILD_API_KEY", "unused"),
            timeout=45,
            max_retries=0,
        )

        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        if self.reply_regex is not None:
            extra_body["structured_outputs"] = {"regex": self.reply_regex}

        def chat(messages, model=None):
            reply = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=CHILD_GENERATION_TOKENS,
                extra_body=extra_body,
            )
            content = reply.choices[0].message.content or ""
            if self.trace_dir is not None:
                record = {
                    "messages": messages,
                    "reply": content,
                    "finish_reason": reply.choices[0].finish_reason,
                    "usage": reply.usage.model_dump() if reply.usage else None,
                }
                path = self.trace_dir / f"{time_ns()}-{uuid4().hex}.json"
                path.write_text(
                    json.dumps(record, ensure_ascii=False), encoding="utf-8"
                )
            return content

        return chat


def children_disabled(*args):
    raise RuntimeError("This run uses the REPL without child model calls.")


def shorten_observation(output, tokenizer):
    tokens = tokenizer.encode(output, add_special_tokens=False)
    if len(tokens) <= COMPACT_OBSERVATION_TOKENS:
        return output
    notice = "\n[Output shortened]"
    end = COMPACT_OBSERVATION_TOKENS - len(
        tokenizer.encode(notice, add_special_tokens=False)
    )
    while end > 0:
        preview = tokenizer.decode(tokens[:end]) + notice
        if (
            len(tokenizer.encode(preview, add_special_tokens=False))
            <= COMPACT_OBSERVATION_TOKENS
        ):
            return preview
        end -= 1
    return notice.strip()


class BenchmarkREPL:
    """One stateful REPL per rollout. TRL exposes execute_code to the root."""

    def __init__(
        self,
        benchmark,
        child_server,
        records=None,
        *,
        max_turns=MAX_TURNS,
        child_prompt=CHILD_PROMPT,
        child_timeout_s=60,
        configure_children=None,
        observation_tokenizer=None,
        batched_children=False,
    ):
        self._benchmark = benchmark
        self._child_server = child_server
        self._records = records
        self._max_turns = max_turns
        self._child_prompt = child_prompt
        self._child_timeout_s = child_timeout_s
        self._configure_children = configure_children
        self._observation_tokenizer = observation_tokenizer
        self._batched_children = batched_children
        self._repl = None

    def reset(self, example_id, question, context_text, grading_json, **kwargs):
        self._close()
        self._example_id = example_id
        self._question = question
        self._grading = json.loads(grading_json)
        self._submitted = None
        self._done = False
        self._turns = []
        self._completed_waits = []
        self._child_waves = []
        launches = []
        self._launches = launches

        def count_child(depth, model, prompt):
            launches.append(depth)

        if self._child_server is None:
            self._repl = LocalREPLEnv(
                llm_query_fn=children_disabled,
                llm_batch_fn=children_disabled,
                max_output_length=3000,
            )
        else:
            controller = create_server_recursive_controller(
                self._child_server(),
                max_depth=2,
                max_iterations=4,
                system_prompt=self._child_prompt,
                max_batch_workers=CHILDREN_PER_WAVE,
                per_child_timeout_s=self._child_timeout_s,
                managed_children=ManagedChildConfig(chat_factory=self._child_server),
                on_subcall_start=count_child,
            )
            if self._batched_children:
                self._configure_batch_waves(controller)
            elif self._configure_children is not None:
                self._configure_children(controller.children, lambda: len(self._turns))
            elif self._records is not None:
                wait = controller.children.wait

                def record_wait(handle, timeout_s=30.0):
                    reply = wait(handle, timeout_s=timeout_s)
                    if reply:
                        self._completed_waits.append(
                            {"handle": handle, "turn": len(self._turns)}
                        )
                    return reply

                controller.children.wait = record_wait
            self._repl = LocalREPLEnv(
                recursive_controller=controller,
                max_output_length=3000,
            )
        self._repl.reset(
            context=context_text,
            task_prompt=question,
            max_iterations=self._max_turns + int(self._batched_children),
        )
        if self._batched_children:
            setup = self._repl.execute(OOLONG_REPL_HELPERS)
            if not setup.observation.result.success:
                raise RuntimeError(
                    f"Could not initialize OOLONG helpers: {setup.observation.result.exception}"
                )

    def _rollout_stop_reason(self):
        if self._submitted is not None:
            return "accepted_final"
        if self._done:
            return "repl_turn_limit"
        return None

    def _configure_batch_waves(self, controller):
        query_batch = controller.rlm_batch_fn

        def collect_waves(prompts, model=None):
            if not isinstance(prompts, list) or any(
                not isinstance(prompt, str) for prompt in prompts
            ):
                raise TypeError("rlm_query_batched expects a list of prompt strings.")
            replies = []
            for start in range(0, len(prompts), CHILDREN_PER_WAVE):
                wave = prompts[start : start + CHILDREN_PER_WAVE]
                errors = []
                for reply in query_batch(wave, model):
                    try:
                        reply = normalize_child_reply(reply)
                    except RuntimeError:
                        if not reply.startswith("Error:"):
                            reply = "Error: child returned an invalid label map."
                        errors.append(reply)
                    replies.append(reply)
                self._child_waves.append(
                    {
                        "requested": len(wave),
                        "usable": len(wave) - len(errors),
                        "errors": errors,
                    }
                )
            return replies

        controller.rlm_batch_fn = collect_waves

    def execute_code(self, code: str) -> str:
        """Execute Python in the persistent REPL.

        Args:
            code: Python source to execute. Use context to access the benchmark input.

        Returns:
            The printed output, a short execution error, or a submission status.
        """
        if self._done:
            return "The episode has ended."
        step = self._repl.execute(code)
        self._done = step.done
        result = step.observation.result
        if step.done:
            if result.success:
                self._submitted = self._repl.state().final_answer
            output = (
                "Answer submitted."
                if self._submitted is not None
                else "REPL turn limit reached."
            )
        elif not result.success:
            error = (result.exception or result.stderr).strip()
            output = error.splitlines()[-1][:240] if error else "Execution failed."
        else:
            output = result.stdout.strip() or "No output."
        if self._observation_tokenizer is not None:
            output = shorten_observation(output, self._observation_tokenizer)
        if self._records is not None:
            self._turns.append({"code": code, "observation": output})
        return output

    def get_reward(self) -> float:
        # TRL also calls this when a rollout ends without a final answer.
        self._close()
        self._done = True
        reward = score_answer(self._benchmark, self._grading, self._submitted)
        if self._records is not None:
            self._records.append(
                {
                    "id": self._example_id,
                    "question": self._question,
                    "answer": self._submitted,
                    "score": reward,
                    "child_launches": len(self._launches),
                    "completed_waits": self._completed_waits,
                    "child_waves": self._child_waves,
                    "turns": self._turns,
                }
            )
        return reward

    def _close(self):
        if self._repl is not None:
            self._repl.close()
            self._repl = None


def run(args):
    from trl import GRPOConfig

    GRPOTrainer = load_grpo_trainer()

    training = args.command == "train"
    records = [] if not training or args.record_rollouts else None
    generations = ROLLOUTS_PER_QUESTION if training else args.rollouts_per_question
    sample_training = not training and args.training_split
    root_thinking = args.root_thinking
    child_server = None
    system_prompt = ROOT_PROMPT
    batched_oolong = args.batched_oolong
    child_prompt = BATCHED_CHILD_PROMPT if batched_oolong else CHILD_PROMPT
    if not args.no_children:
        child_server = ChildServer(
            args.child_url,
            args.child_model,
            reply_regex=BATCHED_CHILD_REPLY if batched_oolong else None,
        )
        system_prompt += "\n" + (
            BATCHED_OOLONG_PROMPT if batched_oolong else MANAGED_PROMPT
        )
    observation_tokenizer = None
    if args.compact_oolong or batched_oolong:
        from transformers import AutoTokenizer

        if not batched_oolong:
            system_prompt += "\n" + COMPACT_OOLONG_PROMPT
        observation_tokenizer = AutoTokenizer.from_pretrained(args.model)
    limit = args.steps * args.questions_per_step if training else args.questions
    length = "short" if training else args.length
    oolong_tokens = args.oolong_context_tokens
    questions = load_examples(
        args.benchmark,
        length,
        limit,
        args.seed,
        system_prompt,
        training=training or sample_training,
        oolong_tokens=oolong_tokens,
    )
    if args.expected_manifest is not None:
        manifest = json.loads(args.expected_manifest.read_text())
        selected = [
            {
                "id": row["example_id"],
                "question": row["question"],
                "context_sha256": sha256(row["context_text"].encode()).hexdigest(),
            }
            for row in questions
        ]
        if selected != manifest["examples"]:
            raise ValueError("Question selection differs from the pinned manifest.")
    if sample_training and len(questions) != args.questions:
        raise ValueError(
            f"Expected {args.questions} questions, found {len(questions)}."
        )
    with ExitStack() as envs:

        def environment_factory():
            environment = BenchmarkREPL(
                args.benchmark,
                child_server,
                records,
                child_prompt=child_prompt,
                observation_tokenizer=observation_tokenizer,
                batched_children=batched_oolong,
            )
            envs.callback(environment._close)
            return environment

        options = {}
        if training:
            from peft import LoraConfig

            options["peft_config"] = LoraConfig(
                r=16, lora_alpha=32, target_modules=TEXT_LORA_TARGETS
            )

        rollout_batches = []
        trainer_type = GRPOTrainer
        if records is not None:

            class RecordingGRPOTrainer(GRPOTrainer):
                def _generate_and_score_completions(self, inputs):
                    first = len(records)
                    batch = super()._generate_and_score_completions(inputs)
                    loss_mask = batch["completion_mask"].bool()
                    if "tool_mask" in batch:
                        loss_mask = loss_mask & batch["tool_mask"].bool()
                    trainable = loss_mask.any(dim=1)
                    generated_records = records[first:]
                    if [row["id"] for row in generated_records] != [
                        row["example_id"] for row in inputs
                    ]:
                        raise RuntimeError(
                            "Rollout diagnostics and reward records are out of order."
                        )
                    for row, diagnostics, token_count, advantage in zip(
                        generated_records,
                        self._openenv_rollout_diagnostics,
                        loss_mask.sum(dim=1).tolist(),
                        batch["advantages"].tolist(),
                        strict=True,
                    ):
                        row["termination"] = {
                            **diagnostics,
                            "trainable_tokens": token_count,
                            "advantage": advantage,
                        }
                    rollout_batches.append(
                        {
                            "optimizer_step": self.state.global_step + 1,
                            "rollouts": trainable.numel(),
                            "trainable_tokens": int(loss_mask.sum().item()),
                            "positive_advantage_rollouts_with_trainable_tokens": int(
                                (trainable & (batch["advantages"] > 0)).sum().item()
                            ),
                        }
                    )
                    return batch

            trainer_type = RecordingGRPOTrainer

        trainer = trainer_type(
            model=args.model,
            environment_factory=environment_factory,
            train_dataset=questions,
            eval_dataset=None if training else questions,
            args=GRPOConfig(
                output_dir=str(args.output_dir),
                model_init_kwargs={"dtype": "bfloat16"},
                max_steps=args.steps if training else 1,
                seed=args.seed,
                bf16=True,
                learning_rate=5e-6,
                lr_scheduler_type="constant",
                num_generations=ROLLOUTS_PER_QUESTION,
                num_generations_eval=1 if training else generations,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=ROLLOUTS_PER_QUESTION
                * (args.questions_per_step if training else 1),
                gradient_checkpointing=training,
                per_device_eval_batch_size=1 if training else args.eval_batch_size,
                chat_template_kwargs={"enable_thinking": root_thinking},
                temperature=TEMPERATURE,
                max_completion_length=MAX_COMPLETION_LENGTH,
                max_tool_calling_iterations=MAX_TURNS,
                vllm_max_model_length=6144,
                use_vllm=True,
                vllm_mode="colocate",
                vllm_gpu_memory_utilization=0.35,
                vllm_importance_sampling_mode="token_truncate",
                vllm_importance_sampling_clip_max=2.0,
                vllm_importance_sampling_correction=training,
                mask_truncated_completions=True,
                logging_steps=1,
                save_steps=10,
                save_total_limit=2,
                report_to="trackio" if training else "none",
                project="openenv-rlm-length-generalization",
                run_name=args.output_dir.name,
                push_to_hub=False,
            ),
            **options,
        )
        if training:
            lora_b_before = {}
            if records is not None:
                lora_b_before = {
                    name: param.detach().cpu().clone()
                    for name, param in trainer.model.named_parameters()
                    if param.requires_grad and "lora_B" in name
                }
            trainer_metrics = trainer.train().metrics
            trainer.save_model()
            trainer.save_state()
            if records is not None:
                deltas = [
                    float(
                        (param.detach().float().cpu() - lora_b_before[name].float())
                        .abs()
                        .max()
                    )
                    for name, param in trainer.model.named_parameters()
                    if name in lora_b_before
                ]
                verification = {
                    "optimizer_steps": trainer.state.global_step,
                    "lora_b_tensors": len(deltas),
                    "changed_lora_b_tensors": sum(delta > 0 for delta in deltas),
                    "all_lora_b_changes_finite": all(
                        math.isfinite(delta) for delta in deltas
                    ),
                    "max_abs_lora_b_change": max(deltas, default=0.0),
                    "rollout_batches": rollout_batches,
                }
                print(json.dumps(verification))
        else:
            trainer_metrics = trainer.evaluate()

    if records is not None:
        ids = questions["example_id"]
        counts = Counter(row["id"] for row in records)
        if not training and counts != {question_id: generations for question_id in ids}:
            raise RuntimeError("Evaluation produced an unexpected number of rollouts.")
        order = {question_id: index for index, question_id in enumerate(ids)}
        bundle = {
            "model": args.model,
            "benchmark": args.benchmark,
            "dataset_revision": DATASET_REVISIONS[args.benchmark],
            "length": length,
            "child_model": args.child_model if child_server is not None else None,
            "seed": args.seed,
            "protocol": {
                "root_prompt": system_prompt,
                "child_prompt": child_prompt,
                "temperature": TEMPERATURE,
                "max_turns": MAX_TURNS,
                "max_completion_length": MAX_COMPLETION_LENGTH,
                "child_generation_tokens": CHILD_GENERATION_TOKENS,
                "oolong_context_tokens": oolong_tokens,
            },
            "split": "training" if training or sample_training else "held-out",
            "rollouts_per_question": generations,
            "trainer_metrics": trainer_metrics,
            "episodes": records
            if training
            else sorted(records, key=lambda row: order[row["id"]]),
        }
        if training:
            bundle["verification"] = verification
        if observation_tokenizer is not None:
            bundle["protocol"]["max_observation_tokens"] = COMPACT_OBSERVATION_TOKENS
        if batched_oolong:
            bundle["protocol"]["children_per_wave"] = CHILDREN_PER_WAVE
        if root_thinking:
            bundle["protocol"]["root_thinking"] = True
        args.output_dir.mkdir(parents=True, exist_ok=True)
        name = "training-rollouts.json" if training else "evaluation.json"
        (args.output_dir / name).write_text(
            json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


def merge(args):
    from shutil import copytree
    from tempfile import TemporaryDirectory

    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = (
        args.base_model
        or PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    )
    model = AutoModelForImageTextToText.from_pretrained(
        base, device_map="cpu", dtype="bfloat16"
    )
    merged = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    with TemporaryDirectory() as staging:
        merged.save_pretrained(staging)
        AutoProcessor.from_pretrained(base).save_pretrained(staging)
        copytree(staging, args.output_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train a root LoRA adapter.")
    train.add_argument("--steps", type=int, default=50)
    train.add_argument("--questions-per-step", type=int, default=2)
    train.add_argument("--record-rollouts", action="store_true")
    evaluate = commands.add_parser("evaluate", help="Evaluate a full root checkpoint.")
    evaluate.add_argument("--questions", type=int, default=50)
    evaluate.add_argument("--rollouts-per-question", type=int, default=1)
    evaluate.add_argument("--eval-batch-size", type=int, default=1)
    evaluate.add_argument("--training-split", action="store_true")
    evaluate.add_argument("--length", choices=("short", "long"), default="long")
    for command in (train, evaluate):
        command.add_argument("--root-thinking", action="store_true")
        command.add_argument("--expected-manifest", type=Path)
        oolong_mode = command.add_mutually_exclusive_group()
        oolong_mode.add_argument("--compact-oolong", action="store_true")
        oolong_mode.add_argument("--batched-oolong", action="store_true")
        command.add_argument(
            "--oolong-context-tokens",
            type=int,
            help="Override the OOLONG context size.",
        )
        command.add_argument("--benchmark", choices=BENCHMARKS, required=True)
        command.add_argument("--model", default=BASE_MODEL)
        command.add_argument(
            "--no-children", action="store_true", help="Use only Python REPL tools."
        )
        prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX")
        child_host = f"{prefix}child" if prefix else "127.0.0.1"
        command.add_argument("--child-url", default=f"http://{child_host}:8001/v1")
        command.add_argument("--child-model", default=BASE_MODEL)
        command.add_argument("--seed", type=int, default=47)
        command.add_argument("--output-dir", type=Path, required=True)
        command.set_defaults(action=run)
    export = commands.add_parser(
        "merge", help="Convert the adapter to a full checkpoint."
    )
    export.add_argument("--adapter", required=True)
    export.add_argument(
        "--base-model", help="Load the base from a pinned local snapshot."
    )
    export.add_argument("--output-dir", type=Path, required=True)
    export.set_defaults(action=merge)
    args = parser.parse_args()
    if args.command == "train" and min(args.steps, args.questions_per_step) < 1:
        parser.error("Training needs at least one step and one question per step.")
    if args.command == "evaluate":
        if args.questions < 1:
            parser.error("Evaluation needs at least one question.")
        if args.rollouts_per_question < 1 or (
            args.eval_batch_size < args.rollouts_per_question
            or args.eval_batch_size % args.rollouts_per_question
        ):
            parser.error(
                "The evaluation batch size must be a positive multiple of rollouts per question."
            )
        if args.training_split and args.length != "short":
            parser.error("The training split is available only for short contexts.")
    if args.command != "merge":
        if (args.compact_oolong or args.batched_oolong) and (
            args.benchmark != "oolong" or args.no_children
        ):
            parser.error(
                "The OOLONG rollout modes require OOLONG with children enabled."
            )
        if args.oolong_context_tokens is not None and (
            args.benchmark != "oolong" or args.oolong_context_tokens < 1
        ):
            parser.error(
                "--oolong-context-tokens needs a positive value and the oolong benchmark."
            )
    args.action(args)


if __name__ == "__main__":
    main()
