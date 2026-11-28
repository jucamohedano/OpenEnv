"""Apply the example's terminal-rollout patch to an isolated copy of TRL 1.18."""

import subprocess
import sys
from functools import cache
from importlib.metadata import version
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory


@cache
def load_grpo_trainer():
    if version("trl") != "1.18.0":
        raise RuntimeError("The terminal-rollout patch requires TRL 1.18.0.")
    source = find_spec("trl.trainer.grpo_trainer")
    patch = Path(__file__).with_name("patches") / "trl-1.18.0-terminal-rollouts.patch"
    scratch = TemporaryDirectory(prefix="openenv-grpo-")
    patched = Path(scratch.name) / "grpo_trainer.py"
    subprocess.run(
        [
            "patch",
            "--batch",
            "--quiet",
            "--fuzz=0",
            "--output",
            str(patched),
            source.origin,
            str(patch),
        ],
        check=True,
    )
    name = "trl.trainer._openenv_grpo_trainer"
    spec = spec_from_file_location(name, patched)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module._openenv_source_dir = scratch
    return module.GRPOTrainer
