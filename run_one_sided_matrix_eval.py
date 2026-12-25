
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import torch


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from App.core import (
    TempoKey,
    goa_simplified_tempo_restore,
    permutation_accuracy,
    recover_one_sided_tempo,
    tempo_encrypt_weight,
)
from App.model_adapters import (
    ARCHITECTURES,
    canonical_matrix,
    default_finetuned_pairs,
    default_public_source,
    load_state,
    matrix_names,
    require_github_environment,
)


def _stable_seed(base_seed: int, name: str, side: str) -> int:
    digest = hashlib.sha256((side + "\0" + name).encode("utf-8")).digest()
    offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return int((base_seed + offset) % (2**31 - 1))


def _mean(items: Sequence[Mapping[str, object]], key: str) -> float:
    return sum(float(item[key]) for item in items) / max(len(items), 1)


def evaluate_single_matrix(
    name: str,
    reference: torch.Tensor,
    plaintext: torch.Tensor,
    *,
    seed: int,
    scale_min: float,
    scale_max: float,
    continuous: bool,
    sinkhorn_rounds: int,
    stage2_iterations: int,
    device: torch.device,
) -> Dict[str, object]:
    ref = reference.to(device=device, dtype=torch.float32)
    plain = plaintext.to(device=device, dtype=torch.float32)
    if ref.shape != plain.shape or ref.ndim != 2:
        raise ValueError("{} shape mismatch: {} vs {}".format(name, list(ref.shape), list(plain.shape)))

    row_seed = _stable_seed(seed, name, "row")
    col_seed = _stable_seed(seed, name, "col")
    row_key = TempoKey.random(
        ref.shape[0],
        seed=row_seed,
        scale_min=scale_min,
        scale_max=scale_max,
        continuous=continuous,
        device=device,
    )
    col_key = TempoKey.random(
        ref.shape[1],
        seed=col_seed,
        scale_min=scale_min,
        scale_max=scale_max,
        continuous=continuous,
        device=device,
    )


    cipher = tempo_encrypt_weight(plain, row_key, col_key)


    reduction = recover_one_sided_tempo(
        cipher,
        ref,
        sinkhorn_rounds=sinkhorn_rounds,
        stage2_iterations=stage2_iterations,
        calibrate_gauge_to_range=(scale_min, scale_max),
    )
    goa_res = goa_simplified_tempo_restore(reduction.one_sided_cipher.float(), ref)

    final_col_acc = permutation_accuracy(reduction.col_mapping, col_key.permutation)
    true_col_log = torch.log(col_key.scale.clamp_min(1e-8))
    true_col_log_centered = true_col_log - true_col_log.mean()
    pred_col_log_centered = reduction.col_log_coefficients - reduction.col_log_coefficients.mean()
    col_log_err = pred_col_log_centered - true_col_log_centered

    col_rel_log_rmse = float(torch.sqrt(torch.mean(col_log_err.square())).item())
    col_rel_log_mae = float(col_log_err.abs().mean().item())
    col_within_10 = float((col_log_err.abs() < math.log(1.10)).float().mean().item())
    goa_weight_rel_err = float(
        (torch.linalg.norm(goa_res.restored_weight.float() - plain)
         / torch.linalg.norm(plain).clamp_min(1e-12)).item()
    )

    return {
        "name": name,
        "shape": list(ref.shape),
        "col_mapping": [int(x) for x in reduction.col_mapping.detach().cpu().tolist()],
        "col_coefficients": [float(x) for x in reduction.col_coefficients.detach().cpu().tolist()],
        "col_log_coefficients": [float(x) for x in reduction.col_log_coefficients.detach().cpu().tolist()],
        "one_sided_col_permutation_accuracy": final_col_acc,
        "col_coefficient_relative_log_rmse": col_rel_log_rmse,
        "col_coefficient_relative_log_mae": col_rel_log_mae,
        "col_coefficient_within_10_percent": col_within_10,
        "goa_restored_weight_relative_error": goa_weight_rel_err,
        "public_residual_rmse_stage1": reduction.initial_residual_rmse,
        "public_residual_rmse_final": reduction.final_residual_rmse,
        "col_match_confidence": reduction.col_match_confidence,
        "valid_fraction": reduction.valid_fraction,
    }


def run_dataset_pair(
    architecture: str,
    dataset: str,
    finetuned_path: Path,
    public_source: str,
    *,
    seed: int,
    scale_min: float,
    scale_max: float,
    continuous: bool,
    sinkhorn_rounds: int,
    stage2_iterations: int,
    max_matrices: int,
    device: torch.device,
) -> Dict[str, object]:
    t0 = time.time()
    print(f"[{architecture} / {dataset}] loading public={public_source} and private={finetuned_path}", flush=True)
    public_state = load_state(public_source, architecture)
    fine_state = load_state(str(finetuned_path), architecture, public_fallback_state=public_state)
    names = matrix_names(fine_state, architecture, max_matrices=max_matrices)
    if not names:
        raise RuntimeError(f"No protected matrices matched for {architecture} / {dataset}")

    per_matrix: List[Dict[str, object]] = []
    for idx, name in enumerate(names, 1):
        ref = canonical_matrix(name, public_state[name], architecture)
        plain = canonical_matrix(name, fine_state[name], architecture)
        metrics = evaluate_single_matrix(
            name,
            ref,
            plain,
            seed=seed,
            scale_min=scale_min,
            scale_max=scale_max,
            continuous=continuous,
            sinkhorn_rounds=sinkhorn_rounds,
            stage2_iterations=stage2_iterations,
            device=device,
        )
        per_matrix.append(metrics)
        print(
            f"  [{idx:3d}/{len(names):3d}] {name}: "
            f"col_perm={metrics['one_sided_col_permutation_accuracy']*100:.4f}% "
            f"col_rmse={metrics['col_coefficient_relative_log_rmse']:.5f}",
            flush=True,
        )

    del fine_state, public_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    perfect_col_count = sum(1 for m in per_matrix if m["one_sided_col_permutation_accuracy"] == 1.0)
    summary = {
        "architecture": architecture,
        "dataset": dataset,
        "finetuned": str(finetuned_path),
        "public": public_source,
        "method": "stage1_sinkhorn_plus_stage2_row_cancel_cosine_plus_robust_log_median",
        "seed": seed,
        "matrix_count": len(per_matrix),
        "perfect_col_permutation_matrices": perfect_col_count,
        "mean_one_sided_col_permutation_accuracy": _mean(per_matrix, "one_sided_col_permutation_accuracy"),
        "mean_col_coefficient_relative_log_rmse": _mean(per_matrix, "col_coefficient_relative_log_rmse"),
        "mean_col_coefficient_relative_log_mae": _mean(per_matrix, "col_coefficient_relative_log_mae"),
        "mean_col_coefficient_within_10_percent": _mean(per_matrix, "col_coefficient_within_10_percent"),
        "mean_goa_restored_weight_relative_error": _mean(per_matrix, "goa_restored_weight_relative_error"),
        "elapsed_seconds": time.time() - t0,
        "matrices": per_matrix,
    }
    print(
        f"==> [{architecture} / {dataset} AVERAGE over all {len(per_matrix)} matrices] "
        f"perfect_col={perfect_col_count}/{len(per_matrix)} | "
        f"mean_col_perm={summary['mean_one_sided_col_permutation_accuracy']*100:.4f}% | "
        f"mean_col_rmse={summary['mean_col_coefficient_relative_log_rmse']:.5f}",
        flush=True,
    )
    return summary


def write_summary_tables(
    experiments: Sequence[Mapping[str, object]],
    output_dir: Path,
    stem: str = "one_sided_recovery_table",
) -> None:
    md_path = output_dir / f"{stem}.md"
    csv_path = output_dir / f"{stem}.csv"

    headers = [
        "Architecture",
        "Dataset",
        "Matrices",
        "Final Col Perm Acc (%)",
        "Col Coeff Rel Log-RMSE",
    ]

    rows = []
    for exp in experiments:
        rows.append([
            str(exp["architecture"]),
            str(exp["dataset"]),
            str(exp["matrix_count"]),
            f"{float(exp['mean_one_sided_col_permutation_accuracy']) * 100:.4f}",
            f"{float(exp['mean_col_coefficient_relative_log_rmse']):.6f}",
        ])

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    md_lines = [
        "# One-Sided Tempo Reduction: Permutation & Coefficient Recovery Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote tables to {md_path} and {csv_path}", flush=True)


def collect_experiments_from_dir(output_dir: Path) -> List[Dict[str, object]]:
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
                compact = {k: v for k, v in data.items() if k != "matrices"}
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
    parser = argparse.ArgumentParser(description="Run matrix-level Tempo recovery evaluation")
    parser.add_argument(
        "--root",
        default=None,
        help="Repository root directory (defaults to parent of App)",
    )
    parser.add_argument(
        "--architecture",
        action="append",
        choices=ARCHITECTURES,
        help="Architecture(s) to evaluate; defaults to all (bert, gpt2, gpt2-xl, vit)",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Optional dataset filter (e.g. sst2, mnli, qqp, qnli, cifar_10, cifar_100, food101)",
    )
    parser.add_argument("--public", help="Optional override for public pretrained checkpoint")
    parser.add_argument("--finetuned", help="Optional override for private finetuned checkpoint")
    parser.add_argument("--output-dir", default="App/results/one_sided_matrix")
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
    parser.add_argument("--max-matrices", type=int, default=0, help="0 means all protected matrices")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Only aggregate existing <arch>_<dataset>.json files in --output-dir into summary tables",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parents[1]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / "summary.json"

    if not args.summarize_only:
        device = torch.device(args.device)
        if not args.architecture:
            raise ValueError("--architecture is required so each model uses its GitHub Conda environment")
        architectures = args.architecture
        for arch in architectures:
            require_github_environment(arch)
            pairs = default_finetuned_pairs(root, arch)
            public_source = args.public or default_public_source(root, arch)
            selected_datasets = [d for d in (args.dataset or list(pairs.keys())) if d in pairs]
            for dataset in selected_datasets:
                fine_path = Path(args.finetuned) if args.finetuned else pairs[dataset]
                result = run_dataset_pair(
                    arch,
                    dataset,
                    fine_path,
                    public_source,
                    seed=args.seed,
                    scale_min=args.scale_min,
                    scale_max=args.scale_max,
                    continuous=not args.integer_scales,
                    sinkhorn_rounds=args.sinkhorn_rounds,
                    stage2_iterations=args.stage2_iterations,
                    max_matrices=args.max_matrices,
                    device=device,
                )
                per_pair_file = output_dir / f"{arch}_{dataset}.json"
                per_pair_file.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    all_experiments = collect_experiments_from_dir(output_dir)
    summary_file.write_text(json.dumps({"experiments": all_experiments}, indent=2) + "\n", encoding="utf-8")
    by_arch: Dict[str, List[Dict[str, object]]] = {}
    for exp in all_experiments:
        arch = str(exp["architecture"])
        dataset = str(exp["dataset"])
        by_arch.setdefault(arch, []).append(exp)
        write_summary_tables([exp], output_dir, stem=f"one_sided_recovery_table_{arch}_{dataset}")
    for arch, arch_experiments in by_arch.items():
        write_summary_tables(arch_experiments, output_dir, stem=f"one_sided_recovery_table_{arch}")
    write_summary_tables(all_experiments, output_dir, stem="one_sided_recovery_table")


if __name__ == "__main__":
    main()
