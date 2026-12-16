"""prime-rl LoRA SFT that also writes a PEFT adapter at every checkpoint (Nov 24, blog experiment 3).

prime-rl's SFT checkpoints are distributed (DCP) training states (Oct 13 pin and Nov 24 upstream alike); the PEFT adapter vLLM loads is written only by the
weight broadcast, which SFT uses only with online evals. This wrapper runs the stock launcher and trainer unchanged,
except that the trainer's checkpoint manager also saves the adapter, with the same code the filesystem weight
broadcast uses (prime_rl/transports/weights/filesystem.py):
    <output_dir>/adapters/step_<N>/{adapter_model.safetensors, adapter_config.json}

    PYTHONPATH=scripts/time_aware/distill /tmp/mar_rl/prime-rl/.venv/bin/python scripts/time_aware/distill/sft_adapters.py \
        @ environments/time_aware/configs/sft_qwen35_27b_dataA.toml [--max-steps N ...]
Launcher mode (default) patches the torchrun command to run this module as the trainer; trainer mode is selected by
TA_SFT_TRAINER=1, which the launcher sets for its children.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

TRAINER_ENV = "TA_SFT_TRAINER"


def _launcher_module():
    """The module whose torchrun_cmd starts the trainer: prime_rl.entrypoints.launcher upstream (Nov 2026),
    prime_rl.entrypoints.sft in the pinned 9b1904e7d of Oct 13."""
    import importlib
    for name in ("prime_rl.entrypoints.launcher", "prime_rl.entrypoints.sft"):
        try:
            m = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(m, "torchrun_cmd"):
            return m
    raise RuntimeError("no prime-rl launcher with torchrun_cmd found")


def launcher() -> None:
    import prime_rl.entrypoints.sft as E
    L = _launcher_module()
    orig = L.torchrun_cmd

    def torchrun_cmd(module, *a, **k):
        assert module == "prime_rl.trainer.sft.train", module
        return orig("sft_adapters", *a, **k)

    L.torchrun_cmd = torchrun_cmd
    os.environ[TRAINER_ENV] = "1"
    here = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = here + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    E.main()


def trainer() -> None:
    import prime_rl._compat  # noqa: F401  (as the stock trainer: patch ring_flash_attn before other imports)
    import importlib
    from torch.distributed.tensor import DTensor

    from prime_rl.trainer.lora import get_lora_state, save_lora_config
    from prime_rl.trainer.world import get_world
    from prime_rl.utils.weights import save_state_dict

    # upstream: the loop is prime_rl.trainer.train.train, called by prime_rl.trainer.sft.train.main (which imports it
    # by name, so patch before importing that module); Oct 13: both live in prime_rl.trainer.sft.train
    try:
        T = importlib.import_module("prime_rl.trainer.train")
        upstream = hasattr(T, "setup_ckpt_manager") and hasattr(T, "train")
    except ImportError:
        upstream = False
    if not upstream:
        T = importlib.import_module("prime_rl.trainer.sft.train")

    state = {}
    orig_train, orig_setup = T.train, T.setup_ckpt_manager

    def train(config, *a, **k):
        state["config"] = config
        return orig_train(config, *a, **k)

    def setup_ckpt_manager(*a, **k):
        mgr = orig_setup(*a, **k)
        save = mgr.save

        def save_with_adapter(step, model, *sa, **sk):
            # TA_SFT_ADAPTER_ONLY=1 (Nov 30): write only the PEFT adapter. The full training checkpoint (frozen base
            # weights and optimizer, through host RAM) took host memory from ~158 to 26 GB free at step 3 of the
            # 163,840-token smoke; the adapter is all the evaluation needs (no mid-run resume then).
            if os.environ.get("TA_SFT_ADAPTER_ONLY") != "1":
                save(step, model, *sa, **sk)
            cfg = state["config"]
            lora = cfg.model.lora
            if lora is None:
                return
            sd = get_lora_state().adapter_state_dict()
            world = get_world()
            for key, value in list(sd.items()):   # every rank takes part in gathering DTensors
                if isinstance(value, DTensor):
                    value = value.full_tensor()
                if world.is_master:
                    sd[key] = value.to("cpu", non_blocking=False)
            if world.is_master:
                d = Path(cfg.output_dir) / "adapters" / f"step_{step}"
                d.mkdir(parents=True, exist_ok=True)
                save_state_dict(sd, d, save_sharded=False, adapter=True)
                save_lora_config(model, d, rank=lora.rank, alpha=lora.alpha, dropout=lora.dropout)

        mgr.save = save_with_adapter
        return mgr

    T.train, T.setup_ckpt_manager = train, setup_ckpt_manager
    importlib.import_module("prime_rl.trainer.sft.train").main()


if __name__ == "__main__":
    trainer() if os.environ.get(TRAINER_ENV) == "1" else launcher()
