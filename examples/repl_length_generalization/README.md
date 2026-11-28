# Train a REPL agent on short inputs and evaluate on longer inputs

Reproduce the length-generalization design from [Zhang, Chakraborty, and Khattab, Section 3.1](https://arxiv.org/html/2611.28298v1#S3.SS1)
with a Qwen3.5-4B root, frozen children, OpenEnv's Python REPL, and TRL GRPO.

- **OOLONG** (`oolong`) uses `trec_coarse` at **32K → 256K**. The root classifies batches of question lines with child models, then aggregates in Python.
- **GraphWalks** (`graphwalks`) uses **≤128K → 256K–1M**. The root can parse the edges and compute the answer directly in Python. The score is node-set F1.
- **LongBench-Pro** (`longbenchpro`) uses the English **32K → 256K** buckets and the per-task graders, excluding summarization as in the reference setup.

`repl_grpo.py` trains a LoRA adapter, merges it for evaluation, and evaluates checkpoints. `benchmarks.py`
loads data and grades submissions, with adapted reference graders attributed in the source. `report.py`
compares matched evaluations and plots saved trainer rewards.

## Run the 4K OOLONG pilot on one GPU

Stage this directory in a private HF bucket and put the SFT adapter in the bucket's `epoch-one/` directory.
The job uses one A100 for training, root generation, and the frozen child endpoint. It uses the image's
`patch` command to configure its isolated REPL worker and to load a patched copy of pinned TRL 1.18.0.

```sh
BUCKET="<your-username>/repl-length-generalization"
hf buckets sync . "hf://buckets/$BUCKET/recipe" --exclude '__pycache__/*'
hf jobs run --flavor a100-large --timeout 55m \
  -v "hf://buckets/$BUCKET:/work:rw" ghcr.io/astral-sh/uv:python3.12-bookworm \
  bash /work/recipe/run_grpo_job.sh /work/recipe /work/4k-pilot /work/epoch-one \
  --benchmark oolong --oolong-context-tokens 4096 --steps 5 --questions-per-step 2 \
  --batched-oolong --root-thinking --record-rollouts
```

The root gets 4,096 tokens per rollout and the child gets up to 2,048 generated tokens per call. The root
can use an individual child or batched calls. The REPL helpers number selected rows, slice them into batches,
and check that the replies cover every selected row exactly once. An accepted final answer ends the rollout
and preserves the sampled submission tokens. The rollout report includes the stop reason, token counts,
mask outcome, and reward for each rollout. LoRA targets the language-model layers.

The GRPO adapter applies to the merged SFT model. To merge or serve it later, first rebuild the merged SFT
checkpoint from the same SFT adapter and base revision. Pass that checkpoint as `merge --base-model` when
merging the GRPO adapter. Trackio files are saved alongside the checkpoint in the output bucket.

## Run with a separate child server

Run from this directory. Use an `hf` CLI with [Jobs network groups](https://huggingface.co/docs/hub/jobs-configuration#network-groups).
Log in to submit Jobs and create a private output bucket. The child endpoint is reachable within the Jobs network,
and the training recipe does not pass a Hub token into the containers.

```sh
hf auth login
BUCKET="<your-username>/repl-length-generalization"
hf buckets create "$BUCKET" --private
hf buckets sync . "hf://buckets/$BUCKET/recipe" --exclude '__pycache__/*'

hf jobs run --detach --flavor a10g-small --timeout 6h \
  --network-group repl-length --network-alias child vllm/vllm-openai:v0.29.0 \
  vllm serve Qwen/Qwen3.5-4B --host 0.0.0.0 --port 8001 --max-model-len 8192
```

Wait for the child service in `hf jobs logs -f CHILD_JOB_ID`. Start with `STEPS=1` and `QUESTIONS=3`
in a dedicated output directory. The training script defaults to 50 steps, two questions per step,
and four rollouts per question. Evaluation defaults to 50 examples.

```sh
TASK=oolong
STEPS=1
QUESTIONS=3
RUN=/outputs/$TASK-smoke
VOLUME="hf://buckets/$BUCKET:/outputs:rw"

hf jobs uv run --flavor a100-large --timeout 2h --network-group repl-length \
  --env PYTHONPATH=/outputs/recipe --env TRACKIO_DIR=/outputs/trackio \
  --env TRACKIO_STORAGE_MODE=jsonl -v "$VOLUME" repl_grpo.py train \
  --benchmark "$TASK" --steps "$STEPS" --output-dir "$RUN/adapter"

hf jobs uv run --flavor cpu-upgrade --timeout 30m --env PYTHONPATH=/outputs/recipe \
  -v "$VOLUME" repl_grpo.py merge --adapter "$RUN/adapter" --output-dir "$RUN/merged"

for arm in before after repl-only; do
  flags=()
  case "$arm" in
    before) model=Qwen/Qwen3.5-4B ;;
    after) model="$RUN/merged" ;;
    repl-only) model="$RUN/merged"; flags=(--no-children) ;;
  esac
  hf jobs uv run --flavor a100-large --timeout 1h --network-group repl-length \
    --env PYTHONPATH=/outputs/recipe -v "$VOLUME" repl_grpo.py evaluate \
    --benchmark "$TASK" --length long --model "$model" --questions "$QUESTIONS" \
    --output-dir "$RUN/$arm" "${flags[@]}"
done

hf jobs cancel CHILD_JOB_ID
hf buckets sync "hf://buckets/$BUCKET" ./artifacts
uv run report.py --trainer-state artifacts/oolong-smoke/adapter/trainer_state.json \
  --before artifacts/oolong-smoke/before/evaluation.json \
  --after artifacts/oolong-smoke/after/evaluation.json \
  --repl-only artifacts/oolong-smoke/repl-only/evaluation.json \
  --output-dir artifacts/oolong-smoke/report
```

Use a fresh output directory for each run. `--length short` evaluates held-out short inputs. `--model`
can select an SFT starting checkpoint, in which case use the same checkpoint for `before`.
For local CUDA, serve the child on port 8001 and use `uv run repl_grpo.py` with local output paths.
Review evaluation first, then use `hf upload` separately if you choose to publish an adapter.

The scripts use released TRL 1.18 and core OpenEnv 0.14. The REPL package is pinned to the OpenEnv revision
containing the isolated worker for generated Python, which arrived after the 0.14 tag.
