"""CPU regression checks for the example's REPL and pinned trainer integration."""

import json
import sys
from collections import defaultdict
from types import SimpleNamespace

import pytest

from repl_grpo import BenchmarkREPL
from terminal_grpo import load_grpo_trainer


def test_oolong_helpers_include_every_row_and_check_coverage():
    pytest.importorskip("smolagents")
    env = BenchmarkREPL("oolong", None, batched_children=True)
    try:
        env.reset("coverage", "Label the selected rows", "", "{}")
        shapes = env.execute_code(
            'rows = [f"row {i}" for i in range(89)]\n'
            "batches = oolong_row_batches(rows)\n"
            "print([len(batch) for batch in batches])\n"
            "print(batches[-1][-1])"
        )
        assert shapes == "[12, 12, 12, 12, 12, 12, 12, 5]\n88: row 88"
        assert (
            env.execute_code(
                'print(oolong_collect_labels([\'{"0":"ENT"}\', \'{"1":"HUM"}\'], 2))'
            )
            == "{'0': 'ENT', '1': 'HUM'}"
        )
        error = env.execute_code('oolong_collect_labels([\'{"0":"ENT"}\'], 2)')
        assert "Incomplete row coverage" in error
        assert "['1']" in error
        error = env.execute_code(
            'oolong_collect_labels([\'{"0":"ENT"}\', \'{"0":"HUM"}\'], 1)'
        )
        assert "Duplicate label for row 0" in error
    finally:
        env._close()


def test_final_keeps_sampled_tokens_and_other_rollouts_keep_running(monkeypatch):
    pytest.importorskip("smolagents")
    pytest.importorskip("trl")
    trainer_type = load_grpo_trainer()
    module = sys.modules[trainer_type.__module__]
    torch = module.torch
    environments = [BenchmarkREPL("oolong", None) for _ in range(2)]
    generated = []
    limit = 4096

    def generate(prompts, *args, **kwargs):
        generated.append(prompts)
        if len(generated) == 1:
            return [[10] * (limit - 5) + [11], [10] * (limit - 5) + [12]], None, None
        return [[21, 22, 2]], None, None

    def parse(_tokenizer, ids, **kwargs):
        if ids[-1] in (11, 12):
            code = "print(FINAL(3))" if ids[-1] == 11 else "print(3)"
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "execute_code",
                            "arguments": {"code": code},
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "Acknowledged."}

    def suffix(messages):
        assert messages[0]["content"] == "3"
        return [41, 42, 43]

    monkeypatch.setattr(module, "parse_response", parse)
    fake = SimpleNamespace(
        accelerator=SimpleNamespace(
            device=torch.device("cpu"), gather=lambda value: value
        ),
        state=SimpleNamespace(num_input_tokens_seen=0),
        model=SimpleNamespace(
            training=False, config=SimpleNamespace(max_position_embeddings=6144)
        ),
        rollout_func=None,
        _tokenize_prompts=lambda prompts: ([[31], [32]], None, {}),
        _generate_single_turn=generate,
        _get_tool_suffix_ids=suffix,
        num_generations_eval=1,
        eos_token_ids=[2],
        max_tool_calling_iterations=16,
        max_completion_length=limit,
        use_vllm=False,
        _is_vlm=False,
        _tokenizer=SimpleNamespace(response_schema={}, pad_token_id=0),
        environments=environments,
        environment_factories=None,
        tools=["execute_code"],
        _sync_tool_dicts=[{"execute_code": env.execute_code} for env in environments],
        _async_tool_dicts=[{}, {}],
        _metrics={"eval": defaultdict(list)},
    )
    fake._tool_call_loop = lambda *args: trainer_type._tool_call_loop(fake, *args)

    try:
        for i, env in enumerate(environments):
            env.reset(
                str(i),
                "Return 3",
                "",
                json.dumps({"answer": "[3]", "answer_type": "ANSWER_TYPE.NUMERIC"}),
            )
        prompts = [[{"role": "user", "content": "Return 3"}]] * 2
        _, ids, masks, *_ = trainer_type._generate(fake, prompts)
        assert len(generated) == 2 and len(generated[1]) == 1
        assert generated[1][0][0] == 32
        assert ids[0] == [10] * (limit - 5) + [11]
        assert all(masks[0])
        assert environments[0].get_reward() == 1.0
        assert environments[1].get_reward() == 0.0
        accepted, clipped = fake._openenv_rollout_diagnostics
        assert accepted["stop_reason"] == "accepted_final" and not accepted["truncated"]
        assert not accepted["ended_with_eos"]
        assert clipped["stop_reason"] == "rollout_token_budget" and clipped["truncated"]
        assert fake._metrics["eval"]["completions/clipped_ratio"] == [0.5]
    finally:
        for env in environments:
            env._close()
