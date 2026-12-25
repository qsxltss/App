
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from App.core import (
    TempoKey,
    goa_simplified_tempo_restore,
    recover_one_sided_tempo,
    tempo_encrypt_weight,
)
from App.model_adapters import (
    ARCHITECTURES,
    canonical_matrix,
    default_finetuned_pairs,
    default_public_source,
    default_vit_pretrained,
    from_canonical_matrix,
    is_gpt2_family,
    load_state,
    matrix_names,
    require_github_environment,
    resolve_hf_cache_dir,
    torch_load_compat,
)


TASK_LABELS = {"mnli": 3, "qqp": 2, "sst2": 2, "qnli": 2}
TASK_TEXT_KEYS = {
    "mnli": ("premise", "hypothesis"),
    "qqp": ("question1", "question2"),
    "sst2": ("sentence", None),
    "qnli": ("question", "sentence"),
}


def _seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _stable_seed(base_seed: int, name: str, side: str) -> int:
    digest = hashlib.sha256((side + "\0" + name).encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int((base_seed + offset) % (2**31 - 1))


def _source_for_transformers(source: str) -> str:
    path = Path(source).expanduser()
    if path.exists() and ((path / "config.json").exists() or (path / "tokenizer.json").exists()):
        return str(path)
    resolved = resolve_hf_cache_dir(source)
    return str(resolved) if resolved is not None else source


def _new_text_model(architecture: str, public_source: str, task: str):
    from transformers import AutoModelForSequenceClassification, GPT2ForSequenceClassification

    source = _source_for_transformers(public_source)
    labels = TASK_LABELS[task]
    if architecture == "bert":
        return AutoModelForSequenceClassification.from_pretrained(
            source, num_labels=labels, local_files_only=True
        )
    model = GPT2ForSequenceClassification.from_pretrained(
        source, num_labels=labels, local_files_only=True
    )
    model.config.pad_token_id = model.config.eos_token_id
    return model


def _load_private_text_model(
    architecture: str,
    checkpoint: Path,
    public_source: str,
    task: str,
):
    from transformers import AutoModelForSequenceClassification, GPT2ForSequenceClassification

    labels = TASK_LABELS[task]
    has_config = (checkpoint / "config.json").exists()
    has_adapter = (checkpoint / "adapter_config.json").exists()

    if has_config and not has_adapter and architecture != "gpt2-xl":
        if architecture == "bert":
            return AutoModelForSequenceClassification.from_pretrained(
                str(checkpoint), num_labels=labels, local_files_only=True
            )
        model = GPT2ForSequenceClassification.from_pretrained(
            str(checkpoint), num_labels=labels, local_files_only=True
        )
        model.config.pad_token_id = model.config.eos_token_id
        return model


    model = _new_text_model(architecture, public_source, task)
    pub_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    priv_state = load_state(str(checkpoint), architecture, public_fallback_state=pub_state)
    compatible = {
        k: v
        for k, v in priv_state.items()
        if k in pub_state and tuple(pub_state[k].shape) == tuple(v.shape)
    }
    if architecture == "gpt2-xl" and "score.weight" not in compatible:
        raise RuntimeError(f"GPT2-XL classification head missing from {checkpoint}")
    model.load_state_dict(compatible, strict=False)
    return model


class _EncodedDataset(Dataset):
    def __init__(self, tensors: Mapping[str, Sequence[Sequence[int]]], labels: Sequence[int]):
        self.tensors = {key: torch.tensor(value, dtype=torch.long) for key, value in tensors.items()}
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.tensors.items()}
        item["labels"] = self.labels[index]
        return item


def _load_recovery_text_data(root: Path, architecture: str, task: str) -> Dataset:
    model_dir = {"bert": "bert", "gpt2": "gpt2_base", "gpt2-xl": "gpt2_xl"}[architecture]
    path = root / "GoA-public" / "data" / "recover_data" / model_dir / task / "recover_data.json"
    if not path.is_file():
        raise FileNotFoundError(f"Recovery data not found: {path}")
    print(f"  Using text recovery dataset: {path}", flush=True)
    payload = json.loads(path.read_text())
    keys = ["input_ids", "attention_mask"]
    if architecture == "bert" and "token_type_ids" in payload:
        keys.append("token_type_ids")
    tensors = {key: payload[key] for key in keys}
    labels = [int(x) for x in payload["label"]]
    return _EncodedDataset(tensors, labels)


def _glue_validation_rows(task: str) -> List[Mapping[str, object]]:
    from datasets import Dataset as ArrowDataset

    cache = Path.home() / ".cache" / "huggingface" / "datasets"
    candidates = list((cache / "glue" / task).rglob("glue-validation*.arrow"))
    if task == "mnli":
        candidates = [p for p in candidates if p.name.endswith("validation_matched.arrow")]
    if not candidates:
        raise FileNotFoundError(f"Local GLUE validation Arrow missing for {task} under {cache}")
    dataset = ArrowDataset.from_file(str(sorted(candidates)[0]))
    return [dataset[index] for index in range(len(dataset))]


class _TokenizedTextDataset(Dataset):
    def __init__(self, tokenizer, task: str, max_length: int, max_examples: int = 0):
        rows = _glue_validation_rows(task)
        if max_examples > 0:
            rows = rows[:max_examples]
        first, second = TASK_TEXT_KEYS[task]
        first_values = [str(row[first]) for row in rows]
        second_values = [None if second is None else str(row[second]) for row in rows]
        pair_values = None if all(value is None for value in second_values) else second_values
        encoded = tokenizer(
            first_values,
            pair_values,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.inputs = {key: value for key, value in encoded.items()}
        self.labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.numel())

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = {key: value[index] for key, value in self.inputs.items()}
        item["labels"] = self.labels[index]
        return item


@torch.no_grad()
def _evaluate_text(
    model,
    tokenizer,
    task: str,
    device: torch.device,
    batch_size: int,
    max_examples: int = 0,
    max_length: int = 512,
) -> Dict[str, float]:
    val_ds = _TokenizedTextDataset(tokenizer, task, max_length=max_length, max_examples=max_examples)
    loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    for batch in tqdm(loader, desc=f"eval {task}", leave=False):
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total += int(labels.numel())
    return {"accuracy": correct / max(total, 1), "examples": total, "max_examples": max_examples}


def _trainer_accuracy(eval_pred) -> Dict[str, float]:
    predictions = eval_pred.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    labels = eval_pred.label_ids
    return {"accuracy": float((predictions.argmax(axis=-1) == labels).mean())}


def _train_text(
    model,
    dataset: Dataset,
    tokenizer,
    task: str,
    *,
    architecture: str,
    epochs: int,
    batch_size: int,
    eval_batch_size: int,
    lr: float,
    weight_decay: float,
    max_steps: int,
    max_length: int,
    max_eval_examples: int,
    trainable: str,
    gradient_accumulation_steps: int,
    fp16: bool,
    output_dir: Path,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    from transformers import Trainer, TrainingArguments, default_data_collator

    if architecture == "gpt2-xl":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["c_fc", "c_attn", "c_proj"],
        )
        model = get_peft_model(model, lora_config).model
        model.config.pad_token_id = tokenizer.pad_token_id
    elif trainable == "head":
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("classifier") or name.startswith("score")
    elif trainable != "all":
        raise ValueError(f"Unknown trainable mode: {trainable}")

    _seed_everything(42)
    eval_dataset = _TokenizedTextDataset(tokenizer, task, max_length, max_eval_examples)

    ta_kwargs = {
        "output_dir": str(output_dir),
        "eval_strategy": "epoch",
        "logging_strategy": "epoch",
        "save_strategy": "no",
        "learning_rate": lr,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "num_train_epochs": epochs,
        "weight_decay": weight_decay,
        "optim": "adamw_torch",
        "lr_scheduler_type": "linear",
        "warmup_ratio": 0.0,
        "warmup_steps": 0,
        "dataloader_num_workers": 2,
        "seed": 42,
        "fp16": fp16 and torch.cuda.is_available(),
        "max_steps": max_steps if max_steps > 0 else -1,
        "disable_tqdm": False,
        "report_to": [],
    }
    trainer_args = TrainingArguments(**ta_kwargs)
    trainer = Trainer(
        model=model,
        args=trainer_args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        compute_metrics=_trainer_accuracy,
    )
    started = time.time()
    train_output = trainer.train()
    eval_metrics = trainer.evaluate(eval_dataset=eval_dataset)
    train_metrics = getattr(train_output, "metrics", {})
    return {
        "epochs_requested": epochs,
        "steps": int(trainer.state.global_step),
        "mean_training_loss": float(train_metrics.get("train_loss", float("nan"))),
        "seconds": time.time() - started,
        "trainable": "lora" if architecture == "gpt2-xl" else trainable,
        "learning_rate": lr,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
    }, {
        "accuracy": float(eval_metrics.get("eval_accuracy", float("nan"))),
        "examples": int(len(eval_dataset)),
        "max_examples": max_eval_examples,
    }


def _restore_observed_weight(
    observed: torch.Tensor,
    public_weight: torch.Tensor,
    *,
    mode: str,
    scale_min: float,
    scale_max: float,
    sinkhorn_rounds: int,
    stage2_iterations: int,
):
    if mode == "bridged_to_goa":
        reduction = recover_one_sided_tempo(
            observed,
            public_weight,
            sinkhorn_rounds=sinkhorn_rounds,
            stage2_iterations=stage2_iterations,
            calibrate_gauge_to_range=(scale_min, scale_max),
        )
        one_sided = reduction.one_sided_cipher
    elif mode == "native_goa_one_sided":
        reduction = None
        one_sided = observed
    else:
        raise ValueError(f"Unknown recovery mode: {mode}")
    restored = goa_simplified_tempo_restore(one_sided, public_weight)
    return reduction, one_sided, restored


def _recover_and_install_weights(
    architecture: str,
    names: Sequence[str],
    state: Dict[str, torch.Tensor],
    private_state: Mapping[str, torch.Tensor],
    *,
    mode: str,
    seed: int,
    scale_min: float = 1.0,
    scale_max: float = 6.0,
    continuous: bool = True,
    sinkhorn_rounds: int,
    stage2_iterations: int,
    device: torch.device,
) -> Tuple[Dict[str, Mapping[str, object]], Dict[str, object]]:
    diagnostics: Dict[str, Mapping[str, object]] = {}
    weight_err_scores: List[float] = []

    for name in names:
        ref = canonical_matrix(name, state[name], architecture).to(device)
        plain = canonical_matrix(name, private_state[name], architecture).to(device)
        row_key = TempoKey.random(
            ref.shape[0],
            seed=_stable_seed(seed, name, "row"),
            scale_min=scale_min,
            scale_max=scale_max,
            continuous=continuous,
            device=device,
        )
        col_key = TempoKey.random(
            ref.shape[1],
            seed=_stable_seed(seed, name, "col"),
            scale_min=scale_min,
            scale_max=scale_max,
            continuous=continuous,
            device=device,
        )

        if mode == "bridged_to_goa":
            cipher = tempo_encrypt_weight(plain, row_key, col_key)
        elif mode == "native_goa_one_sided":
            cipher = plain.index_select(0, row_key.permutation) * row_key.scale[:, None]
        else:
            raise ValueError(f"Unknown recovery mode: {mode}")
        reduction, one_sided_input, goa_res = _restore_observed_weight(
            cipher,
            ref,
            mode=mode,
            scale_min=scale_min,
            scale_max=scale_max,
            sinkhorn_rounds=sinkhorn_rounds,
            stage2_iterations=stage2_iterations,
        )
        restored = goa_res.restored_weight
        with torch.no_grad():
            installed = from_canonical_matrix(restored, architecture, target_dtype=state[name].dtype)
            state[name].copy_(installed.cpu())

        weight_rel_err = float(
            (torch.linalg.norm(restored.float() - plain) / torch.linalg.norm(plain).clamp_min(1e-12)).item()
        )

        weight_err_scores.append(weight_rel_err)

        diagnostics[name] = {
            "shape": list(ref.shape),
            "goa_restored_weight_relative_error": weight_rel_err,
        }

    summary = {
        "mode": mode,
        "matrix_count": len(names),
        "mean_goa_restored_weight_relative_error": sum(weight_err_scores) / max(len(weight_err_scores), 1),
    }
    return diagnostics, summary


def run_text_experiment(
    root: Path,
    architecture: str,
    task: str,
    fine_path: Path,
    public_source: str,
    *,
    args,
) -> Dict[str, object]:
    from transformers import AutoTokenizer

    print(f"[E2E {architecture} / {task}] loading checkpoints...", flush=True)
    pub_raw = load_state(public_source, architecture)
    priv_raw = load_state(str(fine_path), architecture, public_fallback_state=pub_raw)
    names = matrix_names(priv_raw, architecture, max_matrices=args.max_matrices)
    expected_count = {"bert": 72, "gpt2": 48, "gpt2-xl": 192}[architecture]
    if not names or (args.max_matrices == 0 and len(names) != expected_count):
        raise RuntimeError(
            f"Unexpected protected matrix count for {architecture}/{task}: "
            f"found {len(names)}, expected {expected_count}"
        )
    private_matrices = {name: priv_raw[name] for name in names}
    del pub_raw, priv_raw
    gc.collect()

    tokenizer_source = _source_for_transformers(public_source)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True)
    if is_gpt2_family(architecture):
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    recovery_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    result: Dict[str, object] = {
        "architecture": architecture,
        "dataset": task,
        "fine_tuned_checkpoint": str(fine_path),
        "public_checkpoint": public_source,
        "protected_matrix_count": len(names),
        "evaluation": {},
        "fine_tune": {},
    }


    if not args.skip_original_eval:
        original = _load_private_text_model(architecture, fine_path, public_source, task)
        result["evaluation"]["original_finetuned"] = _evaluate_text(
            original, tokenizer, task, device, args.eval_batch_size, args.eval_examples, args.max_length
        )
        del original
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    recovery_dataset = _load_recovery_text_data(root, architecture, task)


    _seed_everything(42)
    bridged_model = _new_text_model(architecture, public_source, task)
    bridged_state = bridged_model.state_dict()
    bridged_diag, bridged_summary = _recover_and_install_weights(
        architecture,
        names,
        bridged_state,
        private_matrices,
        mode="bridged_to_goa",
        seed=args.seed,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        continuous=not args.integer_scales,
        sinkhorn_rounds=args.sinkhorn_rounds,
        stage2_iterations=args.stage2_iterations,
        device=recovery_device,
    )
    bridged_model.load_state_dict(dict(bridged_state), strict=True)
    result["bridged_to_goa_matrix_recovery"] = bridged_summary
    result["bridged_to_goa_matrices"] = bridged_diag

    bridged_ft, bridged_eval = _train_text(
        bridged_model,
        recovery_dataset,
        tokenizer,
        task,
        architecture=architecture,
        epochs=args.epochs,
        batch_size=args.train_batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        max_length=args.max_length,
        max_eval_examples=args.eval_examples,
        trainable=args.trainable,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=args.fp16,
        output_dir=Path(args.output_dir) / "_trainer" / architecture / task / "bridged_to_goa",
    )
    result["fine_tune"]["bridged_to_goa"] = bridged_ft
    result["evaluation"]["bridged_to_goa_after_finetune"] = bridged_eval
    del bridged_model, bridged_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


    if not args.skip_native_one_sided:
        _seed_everything(42)
        native_model = _new_text_model(architecture, public_source, task)
        native_state = native_model.state_dict()
        native_diag, native_summary = _recover_and_install_weights(
            architecture,
            names,
            native_state,
            private_matrices,
            mode="native_goa_one_sided",
            seed=args.seed,
            scale_min=args.scale_min,
            scale_max=args.scale_max,
            continuous=not args.integer_scales,
            sinkhorn_rounds=args.sinkhorn_rounds,
            stage2_iterations=args.stage2_iterations,
            device=recovery_device,
        )
        native_model.load_state_dict(dict(native_state), strict=True)
        result["native_goa_one_sided_matrix_recovery"] = native_summary

        native_ft, native_eval = _train_text(
            native_model,
            recovery_dataset,
            tokenizer,
            task,
            architecture=architecture,
            epochs=args.epochs,
            batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            max_steps=args.max_steps,
            max_length=args.max_length,
            max_eval_examples=args.eval_examples,
            trainable=args.trainable,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            fp16=args.fp16,
            output_dir=Path(args.output_dir) / "_trainer" / architecture / task / "native_goa_one_sided",
        )
        result["fine_tune"]["native_goa_one_sided"] = native_ft
        result["evaluation"]["native_goa_one_sided_after_finetune"] = native_eval
        del native_model, native_state
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del private_matrices
    gc.collect()
    return result


def run_vit_experiment(
    root: Path,
    task: str,
    fine_path: Path,
    public_source: str,
    *,
    args,
) -> Dict[str, object]:
    import torchvision
    from torchvision import transforms

    import timm
    if timm.__version__ != "0.9.16":
        raise RuntimeError(f"GitHub ViT requires timm 0.9.16; found {timm.__version__}")

    class_count = {"cifar_10": 10, "cifar_100": 100, "food101": 101}[task]
    goa_root = root / "GoA-public"
    default_public_checkpoint = default_vit_pretrained(root)
    public_state = load_state(public_source, "vit")
    fine_state = load_state(str(fine_path), "vit")
    names = matrix_names(fine_state, "vit", max_matrices=args.max_matrices)
    if not names or (args.max_matrices == 0 and len(names) != 48):
        raise RuntimeError(
            f"Unexpected protected matrix count for vit/{task}: found {len(names)}, expected 48"
        )

    def new_model():
        _seed_everything(42)
        model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=class_count)
        if Path(public_source).resolve() != default_public_checkpoint.resolve():
            model_state = model.state_dict()
            compatible = {
                k: v for k, v in public_state.items()
                if not k.startswith("head.") and k in model_state and model_state[k].shape == v.shape
            }
            model.load_state_dict(compatible, strict=False)
        return model

    def evaluate_model(model, max_examples: int, desc: str = "ViT eval") -> Dict[str, float]:
        if task in ("cifar_10", "cifar_100"):
            mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
            ds_cls = torchvision.datasets.CIFAR10 if task == "cifar_10" else torchvision.datasets.CIFAR100
            test = ds_cls(
                str(goa_root / "data" / "datasets" / task),
                train=False,
                transform=transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean, std),
                ]),
                download=False,
            )
        else:
            test = torchvision.datasets.Food101(
                str(goa_root / "data" / "datasets" / "food101"),
                split="test",
                transform=transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
                ]),
                download=False,
            )
        if max_examples > 0:
            test = torch.utils.data.Subset(test, range(min(max_examples, len(test))))
        loader = DataLoader(test, batch_size=args.eval_batch_size, shuffle=False, num_workers=4)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in tqdm(loader, desc=desc, leave=False):
                logits = model(inputs.to(device))
                correct += int((logits.argmax(dim=-1).cpu() == labels).sum())
                total += int(labels.numel())
        return {"accuracy": correct / max(total, 1), "examples": total, "max_examples": max_examples}

    def load_recovery_dataset() -> Dataset:
        path = goa_root / "data" / "recover_data" / "ViT" / task / "recover_dataset.pth"
        if not path.is_file():
            raise FileNotFoundError(f"ViT recovery dataset not found: {path}")
        print(f"  Using ViT recovery dataset: {path}", flush=True)
        return torch_load_compat(path, map_location="cpu", weights_only=False)

    def train_vit(model, data: Dataset, label: str) -> Dict[str, object]:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loader = DataLoader(data, batch_size=args.train_batch_size, shuffle=True, num_workers=0)
        if args.trainable == "head":
            for name, parameter in model.named_parameters():
                parameter.requires_grad = name.startswith("head")
        _seed_everything(42)
        model.to(device)
        optimizer = torch.optim.SGD(
            (p for p in model.parameters() if p.requires_grad),
            lr=args.vit_lr,
            momentum=0.9,
            weight_decay=5e-4,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.vit_epochs)
        steps = 0
        losses = []
        started = time.time()
        for epoch in range(args.vit_epochs):
            model.train()
            progress = tqdm(loader, desc=f"{label} epoch {epoch + 1}/{args.vit_epochs}", leave=False)
            for inputs, labels in progress:
                logits = model(inputs.to(device))
                loss = torch.nn.functional.cross_entropy(logits, labels.to(device))
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                steps += 1
                losses.append(float(loss.detach().cpu()))
                if args.max_steps > 0 and steps >= args.max_steps:
                    break
            if args.max_steps > 0 and steps >= args.max_steps:
                break
            scheduler.step()
        return {
            "epochs_requested": args.vit_epochs,
            "steps": steps,
            "mean_training_loss": sum(losses) / max(len(losses), 1),
            "seconds": time.time() - started,
            "trainable": args.trainable,
            "optimizer": "SGD",
            "lr": args.vit_lr,
        }

    recovery_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    result: Dict[str, object] = {
        "architecture": "vit",
        "dataset": task,
        "fine_tuned_checkpoint": str(fine_path),
        "public_checkpoint": public_source,
        "goa_artifact_root": str(goa_root),
        "dataset_dir": str(goa_root / "data" / "datasets" / task),
        "recovery_dataset": str(goa_root / "data" / "recover_data" / "ViT" / task / "recover_dataset.pth"),
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "protected_matrix_count": len(names),
        "evaluation": {},
        "fine_tune": {},
    }

    if not args.skip_original_eval:
        original = new_model()
        original.load_state_dict(fine_state, strict=True)
        result["evaluation"]["original_finetuned"] = evaluate_model(original, args.eval_examples, "original ViT eval")
        del original
        gc.collect()

    data = load_recovery_dataset()


    bridged_model = new_model()
    bridged_state = bridged_model.state_dict()
    bridged_diag, bridged_summary = _recover_and_install_weights(
        "vit",
        names,
        bridged_state,
        fine_state,
        mode="bridged_to_goa",
        seed=args.seed,
        scale_min=args.scale_min,
        scale_max=args.scale_max,
        continuous=not args.integer_scales,
        sinkhorn_rounds=args.sinkhorn_rounds,
        stage2_iterations=args.stage2_iterations,
        device=recovery_device,
    )
    bridged_model.load_state_dict(dict(bridged_state), strict=True)
    result["bridged_to_goa_matrix_recovery"] = bridged_summary
    result["bridged_to_goa_matrices"] = bridged_diag
    result["fine_tune"]["bridged_to_goa"] = train_vit(bridged_model, data, "bridged_to_goa")
    result["evaluation"]["bridged_to_goa_after_finetune"] = evaluate_model(
        bridged_model, args.eval_examples, "bridged_to_goa eval"
    )
    del bridged_model, bridged_state
    gc.collect()


    if not args.skip_native_one_sided:
        native_model = new_model()
        native_state = native_model.state_dict()
        _, native_summary = _recover_and_install_weights(
            "vit",
            names,
            native_state,
            fine_state,
            mode="native_goa_one_sided",
            seed=args.seed,
            scale_min=args.scale_min,
            scale_max=args.scale_max,
            continuous=not args.integer_scales,
            sinkhorn_rounds=args.sinkhorn_rounds,
            stage2_iterations=args.stage2_iterations,
            device=recovery_device,
        )
        native_model.load_state_dict(dict(native_state), strict=True)
        result["native_goa_one_sided_matrix_recovery"] = native_summary
        result["fine_tune"]["native_goa_one_sided"] = train_vit(native_model, data, "native_goa_one_sided")
        result["evaluation"]["native_goa_one_sided_after_finetune"] = evaluate_model(
            native_model, args.eval_examples, "native_goa_one_sided eval"
        )
        del native_model, native_state
        gc.collect()

    del fine_state, public_state
    gc.collect()
    return result


def write_e2e_tables(
    experiments: Sequence[Mapping[str, object]],
    output_dir: Path,
    stem: str = "end_to_end_summary",
) -> None:
    md_path = output_dir / f"{stem}.md"
    csv_path = output_dir / f"{stem}.csv"

    headers = [
        "Architecture",
        "Dataset",
        "Matrices",
        "Original Model Acc (%)",
        "Bridged Two->One->GoA Acc (%)",
        "Native One-Sided GoA Acc (%)",
    ]

    rows = []
    for exp in experiments:
        ev = exp.get("evaluation", {})

        def _fmt_acc(key: str) -> str:
            if key in ev and isinstance(ev[key], Mapping) and "accuracy" in ev[key]:
                return f"{float(ev[key]['accuracy']) * 100:.2f}"
            return "N/A"

        rows.append([
            str(exp.get("architecture", "")),
            str(exp.get("dataset", "")),
            str(exp.get("protected_matrix_count", "")),
            _fmt_acc("original_finetuned"),
            _fmt_acc("bridged_to_goa_after_finetune"),
            _fmt_acc("native_goa_one_sided_after_finetune"),
        ])

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "# End-to-End Evaluation: Two-Sided Tempo -> One-Sided Reduction -> Game-of-Arrows Recovery",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote E2E summary tables to {md_path} and {csv_path}", flush=True)


def collect_e2e_from_dir(output_dir: Path) -> List[Dict[str, object]]:
    order = [
        ("bert", "sst2"),
        ("bert", "qnli"),
        ("bert", "mnli"),
        ("bert", "qqp"),
        ("gpt2", "sst2"),
        ("gpt2", "qnli"),
        ("gpt2", "mnli"),
        ("gpt2", "qqp"),
        ("gpt2-xl", "sst2"),
        ("vit", "cifar_10"),
        ("vit", "cifar_100"),
        ("vit", "food101"),
    ]
    found: Dict[Tuple[str, str], Dict[str, object]] = {}
    for p in sorted(output_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            arch = str(data.get("architecture", ""))
            ds = str(data.get("dataset", ""))
            if arch and ds:
                compact = {k: v for k, v in data.items() if k not in ("bridged_to_goa_matrices",)}
                compact["result_file"] = str(p)
                found[(arch, ds)] = compact
        except Exception:
            continue

    ordered: List[Dict[str, object]] = []
    seen = set()
    for key in order:
        if key in found:
            ordered.append(found[key])
            seen.add(key)
    for key, val in found.items():
        if key not in seen:
            ordered.append(val)
    return ordered


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end Tempo recovery evaluation")
    parser.add_argument("--root", default=None, help="Repository root directory")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="bert")
    parser.add_argument("--dataset", action="append", help="Dataset(s) to run")
    parser.add_argument("--output-dir", default="App/results/end_to_end")
    parser.add_argument("--public", help="Optional public checkpoint override")
    parser.add_argument("--finetuned", help="Optional private finetuned checkpoint override")
    parser.add_argument("--max-matrices", type=int, default=0)
    parser.add_argument("--seed", type=int, default=886)
    parser.add_argument("--scale-min", type=float, default=1.0, help="Minimum Tempo scale factor")
    parser.add_argument("--scale-max", type=float, default=6.0, help="Maximum Tempo scale factor")
    parser.add_argument(
        "--integer-scales",
        action="store_true",
        help="Use discrete integer scales in {1..6} instead of GoA's default continuous [1, 6) float32 scales",
    )
    parser.add_argument("--sinkhorn-rounds", type=int, default=20)
    parser.add_argument("--stage2-iterations", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--fp16", action="store_true", help="Use FP16 training (useful for GPT2-XL)")
    parser.add_argument("--eval-examples", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--trainable", choices=("all", "head"), default="all")
    parser.add_argument("--vit-epochs", type=int, default=10)
    parser.add_argument("--vit-lr", type=float, default=1e-3)
    parser.add_argument("--skip-original-eval", action="store_true")
    parser.add_argument("--skip-native-one-sided", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only aggregate existing <arch>_<dataset>.json files in --output-dir into summary tables",
    )
    args = parser.parse_args()

    _seed_everything(args.seed)
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / "summary.json"

    if not args.summarize_only:
        arch = args.architecture
        require_github_environment(arch)
        pairs = default_finetuned_pairs(root, arch)
        datasets = args.dataset or list(pairs.keys())
        public_source = args.public or default_public_source(root, arch)
        for task in datasets:
            if task not in pairs:
                raise KeyError(f"Unknown dataset {task} for {arch}; available {sorted(pairs.keys())}")
            if args.finetuned:
                fine_path = Path(args.finetuned)
            else:
                fine_path = pairs[task]
            if arch == "vit":
                res = run_vit_experiment(root, task, fine_path, public_source, args=args)
            else:
                res = run_text_experiment(root, arch, task, fine_path, public_source, args=args)

            out_file = output_dir / f"{arch}_{task}.json"
            out_file.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {out_file}", flush=True)

    all_exps = collect_e2e_from_dir(output_dir)
    summary_file.write_text(json.dumps({"experiments": all_exps}, indent=2) + "\n", encoding="utf-8")
    by_arch: Dict[str, List[Dict[str, object]]] = {}
    for exp in all_exps:
        arch = str(exp["architecture"])
        task = str(exp["dataset"])
        by_arch.setdefault(arch, []).append(exp)
        write_e2e_tables([exp], output_dir, stem=f"end_to_end_summary_{arch}_{task}")
    for arch, arch_exps in by_arch.items():
        write_e2e_tables(arch_exps, output_dir, stem=f"end_to_end_summary_{arch}")
    write_e2e_tables(all_exps, output_dir, stem="end_to_end_summary")


if __name__ == "__main__":
    main()
