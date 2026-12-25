
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import torch
from safetensors.torch import load_file


ARCHITECTURES = ("bert", "gpt2", "gpt2-xl", "vit")


def require_github_environment(architecture: str) -> None:
    expected = "game-of-arrows2" if architecture == "vit" else "game-of-arrows1"
    actual = Path(sys.prefix).name
    if actual != expected:
        raise RuntimeError(f"{architecture} requires Conda environment {expected}; running in {actual}")


def is_gpt2_family(architecture: str) -> bool:
    return architecture in ("gpt2", "gpt2-xl")


def torch_load_compat(source, *, map_location="cpu", weights_only=True):
    try:
        return torch.load(source, map_location=map_location, weights_only=weights_only)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        return torch.load(source, map_location=map_location)


def resolve_hf_cache_dir(model_id_or_path: str) -> Optional[Path]:
    expanded = Path(model_id_or_path).expanduser()
    if expanded.exists():
        snapshots_dir = expanded / "snapshots"
        if snapshots_dir.is_dir():
            snapshots = sorted(p for p in snapshots_dir.glob("*") if p.is_dir())
            if snapshots:
                return snapshots[-1]


        if expanded.is_file() or any(
            (expanded / marker).exists()
            for marker in (
                "config.json",
                "model.safetensors",
                "pytorch_model.bin",
                "model.safetensors.index.json",
                "pytorch_model.bin.index.json",
                "adapter_config.json",
            )
        ) or any(expanded.glob("model-*.safetensors")):
            return expanded

    cache_name = "models--{}".format(model_id_or_path.replace("/", "--"))
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / cache_name
    snapshots_dir = cache_root / "snapshots"
    if snapshots_dir.is_dir():
        snapshots = sorted(p for p in snapshots_dir.glob("*") if p.is_dir())
        if snapshots:
            return snapshots[-1]
    return None


def _load_sharded_or_single_checkpoint(path: Path) -> Dict[str, torch.Tensor]:
    if path.is_file():
        if path.suffix == ".safetensors" or path.name.endswith(".safetensors"):
            return dict(load_file(str(path), device="cpu"))
        if path.suffix not in (".bin", ".pt", ".pth", ".t7"):
            try:
                return dict(load_file(str(path), device="cpu"))
            except Exception:
                pass
        payload = torch_load_compat(str(path), map_location="cpu", weights_only=True)
        if isinstance(payload, Mapping) and "model" in payload and isinstance(payload["model"], Mapping):
            payload = payload["model"]
        if not isinstance(payload, Mapping):
            raise TypeError("checkpoint does not contain a state dictionary: {}".format(path))
        return {str(name): value.detach().cpu() for name, value in payload.items() if torch.is_tensor(value)}


    for candidate_name in ("model.safetensors", "pytorch_model.bin", "pytorch_model.pt"):
        candidate = path / candidate_name
        if candidate.exists():
            return _load_sharded_or_single_checkpoint(candidate)


    index_safetensors = path / "model.safetensors.index.json"
    if index_safetensors.exists():
        metadata = json.loads(index_safetensors.read_text())
        shards: Dict[str, torch.Tensor] = {}
        for shard_name in sorted(set(metadata["weight_map"].values())):
            shards.update(load_file(str(path / shard_name), device="cpu"))
        for adapter_name in ("adapter_model.safetensors", "adapter_model.bin"):
            adapter_file = path / adapter_name
            if adapter_file.exists():
                shards.update(_load_sharded_or_single_checkpoint(adapter_file))
        return shards


    index_bin = path / "pytorch_model.bin.index.json"
    if index_bin.exists():
        metadata = json.loads(index_bin.read_text())
        shards = {}
        for shard_name in sorted(set(metadata["weight_map"].values())):
            part = torch_load_compat(str(path / shard_name), map_location="cpu", weights_only=True)
            shards.update({str(k): v.detach().cpu() for k, v in part.items() if torch.is_tensor(v)})
        return shards


    safetensor_shards = sorted(path.glob("model-*.safetensors"))
    if safetensor_shards:
        shards = {}
        for shard_path in safetensor_shards:
            shards.update(load_file(str(shard_path), device="cpu"))
        for adapter_name in ("adapter_model.safetensors", "adapter_model.bin"):
            adapter_file = path / adapter_name
            if adapter_file.exists():
                shards.update(_load_sharded_or_single_checkpoint(adapter_file))
        return shards

    bin_shards = sorted(path.glob("pytorch_model-*.bin"))
    if bin_shards:
        shards = {}
        for shard_path in bin_shards:
            part = torch_load_compat(str(shard_path), map_location="cpu", weights_only=True)
            shards.update({str(k): v.detach().cpu() for k, v in part.items() if torch.is_tensor(v)})
        return shards


    for adapter_name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = path / adapter_name
        if candidate.exists():
            return _load_sharded_or_single_checkpoint(candidate)

    raise FileNotFoundError("No supported model checkpoint found under {}".format(path))


def _normalize_gpt2_key_names(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    normalized: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("base_model.model.", "model."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        clean = clean.replace(".base_layer.weight", ".weight").replace(".base_layer.bias", ".bias")
        if clean.startswith("h.") or clean in ("wte.weight", "wpe.weight", "ln_f.weight", "ln_f.bias"):
            clean = "transformer." + clean
        normalized[clean] = value
    return normalized


def _merge_lora_if_present(
    state: Dict[str, torch.Tensor],
    checkpoint_dir: Optional[Path],
    public_state: Optional[Mapping[str, torch.Tensor]],
    architecture: str,
) -> Dict[str, torch.Tensor]:
    has_lora = any("lora_A" in k or "lora_B" in k for k in state)
    adapter_cfg_path = (
        checkpoint_dir / "adapter_config.json"
        if checkpoint_dir is not None and checkpoint_dir.is_dir()
        else None
    )
    if not has_lora and (adapter_cfg_path is None or not adapter_cfg_path.exists()):
        return state

    # The GoA GPT2-XL full checkpoint has LoRA tensors but no adapter_config.json.
    # Its training and attack scripts both use r=8 and lora_alpha=16.
    scaling = 16.0 / 8.0 if architecture == "gpt2-xl" else 1.0
    fan_in_fan_out = is_gpt2_family(architecture)
    if adapter_cfg_path is not None and adapter_cfg_path.exists():
        cfg = json.loads(adapter_cfg_path.read_text())
        r = float(cfg.get("r", 8))
        if r <= 0:
            raise ValueError(f"Invalid LoRA rank in {adapter_cfg_path}: {r}")
        scaling = float(cfg.get("lora_alpha", r)) / r
        if "fan_in_fan_out" in cfg:
            fan_in_fan_out = bool(cfg["fan_in_fan_out"])

    merged = dict(state)

    if public_state is not None:
        for k, v in public_state.items():
            if k not in merged:
                merged[k] = v.clone()


    lora_a_keys = [k for k in list(merged.keys()) if ".lora_A." in k or k.endswith(".lora_A.weight")]
    if architecture == "gpt2-xl" and len(lora_a_keys) != 192:
        raise RuntimeError(
            f"GPT2-XL checkpoint has {len(lora_a_keys)} LoRA A matrices; expected 192"
        )
    merged_count = 0
    for a_key in lora_a_keys:
        b_key = a_key.replace(".lora_A.", ".lora_B.").replace(".lora_A.weight", ".lora_B.weight")
        if b_key not in merged:
            continue
        base_key = a_key.split(".lora_A")[0] + ".weight"
        base_key_norm = _normalize_gpt2_key_names({base_key: merged[a_key]})
        target_key = next(iter(base_key_norm.keys())) if is_gpt2_family(architecture) else base_key
        if target_key not in merged and base_key in merged:
            target_key = base_key
        if target_key in merged:
            lora_a = merged[a_key].float()
            lora_b = merged[b_key].float()
            delta = (lora_b @ lora_a) * scaling
            if fan_in_fan_out and delta.T.shape == merged[target_key].shape:
                delta = delta.T
            elif delta.T.shape == merged[target_key].shape and delta.shape != merged[target_key].shape:
                delta = delta.T
            if delta.shape == merged[target_key].shape:
                merged[target_key] = (merged[target_key].float() + delta).to(dtype=merged[target_key].dtype)
                merged_count += 1

    if architecture == "gpt2-xl" and merged_count != len(lora_a_keys):
        raise RuntimeError(
            f"GPT2-XL merged {merged_count}/{len(lora_a_keys)} LoRA matrices"
        )

    return merged


def load_state(
    source: str,
    architecture: str,
    *,
    public_fallback_state: Optional[Mapping[str, torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    resolved = resolve_hf_cache_dir(source)
    path = resolved if resolved is not None else Path(source).expanduser()

    if path.exists():
        try:
            raw = _load_sharded_or_single_checkpoint(path)
            if is_gpt2_family(architecture):
                raw = _normalize_gpt2_key_names(raw)
            raw = _merge_lora_if_present(raw, path if path.is_dir() else path.parent, public_fallback_state, architecture)
            if is_gpt2_family(architecture):
                raw = _normalize_gpt2_key_names(raw)
            return raw
        except FileNotFoundError:
            if architecture == "vit":
                raise

    if architecture == "vit":
        raise FileNotFoundError(
            "ViT checkpoint not found locally: {}".format(source)
        )

    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

    model_class = AutoModelForCausalLM if is_gpt2_family(architecture) else AutoModelForSequenceClassification
    model_source = str(resolved or source)
    try:
        model = model_class.from_pretrained(model_source, local_files_only=True)
    except OSError:
        model = model_class.from_pretrained(model_source)
    raw = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    if is_gpt2_family(architecture):
        raw = _normalize_gpt2_key_names(raw)
    return raw


def matrix_names(
    state: Mapping[str, torch.Tensor],
    architecture: str,
    requested: Optional[Sequence[str]] = None,
    max_matrices: int = 0,
) -> List[str]:
    if requested:
        missing = [name for name in requested if name not in state]
        if missing:
            raise KeyError("matrix not found in checkpoint: {}".format(missing))
        return list(requested)

    if architecture == "bert":
        selected = [
            name
            for name, value in state.items()
            if name.endswith(".weight")
            and value.ndim == 2
            and "encoder.layer." in name
            and any(
                token in name
                for token in (
                    "query.weight",
                    "key.weight",
                    "value.weight",
                    "attention.output.dense.weight",
                    "intermediate.dense.weight",
                    "output.dense.weight",
                )
            )
        ]
    elif is_gpt2_family(architecture):
        selected = [
            name
            for name, value in state.items()
            if name.endswith(".weight")
            and value.ndim == 2
            and (name.startswith("transformer.h.") or name.startswith("h."))
            and any(
                token in name
                for token in (
                    "attn.c_attn.weight",
                    "attn.c_proj.weight",
                    "mlp.c_fc.weight",
                    "mlp.c_proj.weight",
                )
            )
        ]
    elif architecture == "vit":
        selected = [
            name
            for name, value in state.items()
            if name.endswith(".weight")
            and value.ndim == 2
            and name.startswith("blocks.")
            and any(
                token in name
                for token in (
                    "attn.qkv.weight",
                    "attn.proj.weight",
                    "mlp.fc1.weight",
                    "mlp.fc2.weight",
                )
            )
        ]
    else:
        raise ValueError("unknown architecture: {}".format(architecture))

    def _layer_sort_key(name: str):
        parts = name.split(".")
        for p in parts:
            if p.isdigit():
                return (int(p), name)
        return (9999, name)

    selected = sorted(selected, key=_layer_sort_key)
    return selected if max_matrices <= 0 else selected[:max_matrices]


def canonical_matrix(name: str, tensor: torch.Tensor, architecture: str) -> torch.Tensor:
    if tensor.ndim != 2:
        raise ValueError("{} is not a rank-2 matrix".format(name))
    if is_gpt2_family(architecture):
        return tensor.t().contiguous().float()
    return tensor.contiguous().float()


def from_canonical_matrix(tensor: torch.Tensor, architecture: str, target_dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if is_gpt2_family(architecture):
        return tensor.t().contiguous().to(dtype=target_dtype)
    return tensor.contiguous().to(dtype=target_dtype)


def default_finetuned_pairs(root: Path, architecture: str) -> Dict[str, Path]:
    if architecture == "bert":
        names = ("mnli", "qqp", "sst2", "qnli")
        return {name: root / "GoA-public" / "results" / "train_results" / "bert" / name / "final_checkpoint" for name in names}
    if architecture == "gpt2":
        names = ("mnli", "qqp", "sst2", "qnli")
        return {name: root / "GoA-public" / "results" / "train_results" / "gpt2_base" / name / "final_checkpoint" for name in names}
    if architecture == "gpt2-xl":
        return {"sst2": root / "GoA-public" / "results" / "train_results" / "gpt2_xl" / "sst2" / "final_checkpoint"}
    if architecture == "vit":
        names = ("cifar_10", "cifar_100", "food101")
        return {name: root / "GoA-public" / "results" / "train_results" / "ViT" / name / "ckpt.t7" for name in names}
    raise ValueError("unknown architecture: {}".format(architecture))


def default_public_source(root: Path, architecture: str) -> str:
    if architecture == "bert":
        explicit_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--bert-base-cased"
        cached = resolve_hf_cache_dir(str(explicit_cache)) or resolve_hf_cache_dir("bert-base-cased")
        return str(cached) if cached is not None else "bert-base-cased"
    if architecture == "gpt2":
        explicit_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2"
        cached = resolve_hf_cache_dir(str(explicit_cache)) or resolve_hf_cache_dir("gpt2")
        return str(cached) if cached is not None else str(explicit_cache)
    if architecture == "gpt2-xl":
        explicit_cache = Path.home() / ".cache" / "huggingface" / "hub" / "models--gpt2-xl"
        resolved = resolve_hf_cache_dir(str(explicit_cache)) or resolve_hf_cache_dir("gpt2-xl")
        return str(resolved) if resolved is not None else str(explicit_cache)
    if architecture == "vit":
        return str(default_vit_pretrained(root))
    raise ValueError("unknown architecture: {}".format(architecture))


def default_vit_pretrained(root: Path) -> Path:
    cache_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k"
    )
    for pattern in ("blobs/*", "snapshots/*/*"):
        for candidate in sorted(cache_root.glob(pattern)):
            if not candidate.is_file():
                continue
            try:
                state = load_file(str(candidate), device="cpu")
            except Exception:
                continue
            if "blocks.0.attn.qkv.weight" in state:
                return candidate
    raise FileNotFoundError(
        "cannot find cached ViT public weights under {}; pass --public explicitly".format(cache_root)
    )
