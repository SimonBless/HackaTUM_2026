"""fairseq / EAT glue (env hk-eat): compose the training config, build the model, convert ESP's eat-all weights
into a fairseq checkpoint that EAT's own training loop can continue from, and load checkpoints for inference.

The config is composed exactly like `fairseq_cli/hydra_train.py` does (hydra_init -> compose -> add_defaults ->
resolve), so the model built here is the same object the training run builds.

Conversion (ESP safetensors -> fairseq checkpoint):
- ESP released the student encoder + CNN decoder, but not the EMA teacher (`_ema`). The teacher is initialised as
  an exact copy of the student (what `make_target_model` does at the start of any EAT run). At the end of ESP's run
  the EMA decay was 0.99999, so teacher and student were nearly identical anyway.
- Loading is strict: every student key must match, nothing may be left over.
"""

import argparse
from pathlib import Path

import torch

from hackatum.paths import MODELS, REPO_ROOT

EAT_DIR = REPO_ROOT / "external" / "EAT"
CONFIG_DIR = REPO_ROOT / "configs" / "eat"
CONFIG_NAME = "continue_meerkat"
ESP_EAT_ALL = MODELS / "eat" / "esp-aves2-eat-all" / "esp-aves2-eat-all.safetensors"
ESP_EAT_ALL_SHA256 = "56159edf43111cd81522bee625dd79c43da80ba795bba85bf394ea1ba182c337"
ESP_EAT_ALL_REVISION = "hf:EarthSpeciesProject/esp-aves2-eat-all@1c082a9c33bab448db4f5534b20be4b0bf2ac244"
CONVERTED_EAT_ALL = MODELS / "eat" / "esp-aves2-eat-all" / "eat-all.fairseq.pt"

# placeholders for the mandatory (???) fields when the config is only used to build the model
_DUMMY = {
    "checkpoint.save_dir": "/nonexistent",
    "checkpoint.finetune_from_model": "/nonexistent",
    "task.data": "/nonexistent",
    "optimization.max_update": "1",
    "model.ema_anneal_end_step": "1",
}


def import_eat() -> None:
    from fairseq import utils

    utils.import_user_module(argparse.Namespace(user_dir=str(EAT_DIR)))


def compose_cfg(overrides: dict[str, str] | None = None, config_dir: Path = CONFIG_DIR, config_name: str = CONFIG_NAME):
    """The resolved fairseq config of a training run, as hydra_train would build it."""
    from hydra.experimental import compose, initialize_config_dir
    from omegaconf import OmegaConf

    from fairseq.dataclass.initialize import add_defaults, hydra_init
    from fairseq.dataclass.utils import omegaconf_no_object_check

    import_eat()
    ov = {**_DUMMY, "common.user_dir": str(EAT_DIR), **(overrides or {})}
    hydra_init(config_name)
    with initialize_config_dir(config_dir=str(Path(config_dir).resolve())):
        cfg = compose(config_name, overrides=[f"{k}={v}" for k, v in ov.items()])
    add_defaults(cfg)
    with omegaconf_no_object_check():
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True, enum_to_str=True))
    OmegaConf.set_struct(cfg, True)
    return cfg


def build_model(cfg):
    from fairseq import tasks

    task = tasks.setup_task(cfg.task)
    return task, task.build_model(cfg.model)


def load_esp_weights(model, path: Path = ESP_EAT_ALL) -> dict:
    """Load ESP's student weights strictly and set the EMA teacher to an exact copy. Returns a small report."""
    from safetensors.torch import load_file

    student = load_file(str(path))
    own = model.state_dict()
    teacher_keys = list(model.ema.model.state_dict().keys())
    missing = sorted(set(own) - set(student) - {"_ema"})
    unexpected = sorted(set(student) - set(own))
    if missing or unexpected:
        raise KeyError(f"key mismatch: missing {missing[:10]} ({len(missing)}), unexpected {unexpected[:10]} "
                       f"({len(unexpected)})")
    not_in_student = [k for k in teacher_keys if k not in student]
    if not_in_student:
        raise KeyError(f"teacher keys without a student counterpart: {not_in_student}")
    full = dict(student)
    full["_ema"] = {k: student[k].clone().float() for k in teacher_keys}
    model.load_state_dict(full, strict=True)
    # sanity: teacher == student on every shared tensor
    t_sd = model.ema.model.state_dict()
    s_sd = model.state_dict()
    max_diff = max(float((t_sd[k].float().cpu() - s_sd[k].float().cpu()).abs().max()) for k in teacher_keys)
    if max_diff != 0.0:
        raise AssertionError(f"teacher differs from student after init (max |diff| {max_diff})")
    return {"n_student_tensors": len(student), "n_teacher_tensors": len(teacher_keys),
            "decoder_tensors": sum("decoder" in k for k in student), "teacher_student_max_abs_diff": max_diff}


def save_checkpoint(path: Path, cfg, model, extra: dict | None = None) -> None:
    """A fairseq checkpoint with the layout Trainer.save_checkpoint writes (no optimizer state, update 0)."""
    from omegaconf import OmegaConf

    state = {
        "args": None,
        "cfg": OmegaConf.to_container(cfg, resolve=True, enum_to_str=True),
        "model": model.state_dict(),
        "criterion": {},
        "optimizer_history": [{"criterion_name": "ModelCriterion", "optimizer_name": "none",
                               "lr_scheduler_state": {}, "num_updates": 0}],
        "task_state": {},
        "extra_state": {"train_iterator": {"epoch": 1, "iterations_in_epoch": 0, "shuffle": True},
                        "previous_training_time": 0.0, "hackatum": extra or {}},
        "last_optimizer_state": None,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.rename(path)


def load_for_inference(ckpt: Path, device: str = "cuda"):
    """Load any EAT fairseq checkpoint (converted or trained) as a student-only encoder in eval mode."""
    from fairseq import checkpoint_utils

    import_eat()
    models, cfg, _ = checkpoint_utils.load_model_ensemble_and_task([str(ckpt)], strict=True)
    model = models[0]
    model.remove_pretraining_modules()
    return model.eval().to(device), cfg
