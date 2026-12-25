
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch
from scipy.optimize import linear_sum_assignment


def _safe_nanmedian_1d(values: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    masked = values.masked_fill(~valid, float("nan"))
    try:
        result = torch.nanmedian(masked, dim=dim).values
    except Exception:
        result = torch.nanmedian(masked.cpu(), dim=dim).values.to(values.device)
    fallback = torch.median(values, dim=dim).values
    return torch.where(torch.isfinite(result), result, fallback)


@dataclass(frozen=True)
class TempoKey:
    permutation: torch.Tensor
    scale: torch.Tensor

    @staticmethod
    def random(
        size: int,
        *,
        seed: Optional[int] = None,
        scale_min: float = 1.0,
        scale_max: float = 6.0,
        continuous: bool = True,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> "TempoKey":
        if size <= 0:
            raise ValueError("size must be positive")
        if scale_min <= 0 or scale_max < scale_min:
            raise ValueError("scale range must be non-empty")

        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(int(seed))

        permutation = torch.randperm(size, generator=generator)
        if continuous:
            span = float(scale_max - scale_min)
            scale = float(scale_min) + span * torch.rand(
                size, generator=generator, dtype=dtype
            )
        else:
            low = int(round(scale_min))
            high = int(round(scale_max))
            scale = torch.randint(
                low, high + 1, (size,), generator=generator, dtype=torch.int64
            ).to(dtype=dtype)

        if device is not None:
            permutation = permutation.to(device)
            scale = scale.to(device)
        return TempoKey(permutation=permutation, scale=scale)


@dataclass(frozen=True)
class OneSidedReductionResult:
    one_sided_cipher: torch.Tensor


    col_mapping: torch.Tensor
    initial_sinkhorn_col_mapping: torch.Tensor
    col_log_coefficients: torch.Tensor
    col_coefficients: torch.Tensor


    row_mapping: torch.Tensor
    initial_sinkhorn_row_mapping: torch.Tensor
    row_log_coefficients: torch.Tensor
    row_coefficients: torch.Tensor


    initial_residual_rmse: float
    final_residual_rmse: float
    col_match_confidence: float
    valid_fraction: float


@dataclass(frozen=True)
class GoARestoreResult:
    restored_weight: torch.Tensor
    row_mapping: torch.Tensor
    row_coefficients: torch.Tensor
    row_cosine_mean: float


def tempo_encrypt_weight(
    weight: torch.Tensor,
    output_key: TempoKey,
    input_key: TempoKey,
) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError("weight must be a rank-2 matrix")
    rows, cols = weight.shape
    if output_key.permutation.numel() != rows or output_key.scale.numel() != rows:
        raise ValueError("output_key size does not match weight rows")
    if input_key.permutation.numel() != cols or input_key.scale.numel() != cols:
        raise ValueError("input_key size does not match weight columns")

    permuted = weight.index_select(0, output_key.permutation).index_select(
        1, input_key.permutation
    )
    row_scale = output_key.scale.to(device=weight.device, dtype=weight.dtype).unsqueeze(1)
    col_scale = input_key.scale.to(device=weight.device, dtype=weight.dtype).unsqueeze(0)
    return permuted * (row_scale / col_scale)


def permutation_accuracy(predicted: torch.Tensor, truth: torch.Tensor) -> float:
    if predicted.shape != truth.shape:
        raise ValueError("permutation shapes must match")
    return float((predicted.cpu() == truth.cpu()).float().mean().item())


def _nanmedian(values: torch.Tensor, valid: torch.Tensor, dim: int) -> torch.Tensor:
    return _safe_nanmedian_1d(values, valid, dim)


def _hungarian_from_cost(cost: torch.Tensor) -> Tuple[torch.Tensor, float]:
    finite_cost = torch.nan_to_num(cost.detach().float().cpu(), nan=1e6, posinf=1e6, neginf=1e6)
    row_ind, col_ind = linear_sum_assignment(finite_cost.numpy())
    mapping = torch.empty(cost.shape[0], dtype=torch.long, device=cost.device)
    mapping[torch.as_tensor(row_ind, dtype=torch.long, device=cost.device)] = torch.as_tensor(
        col_ind, dtype=torch.long, device=cost.device
    )

    if cost.shape[1] < 2:
        return mapping, 0.0
    assigned = finite_cost[torch.arange(finite_cost.shape[0]), mapping.cpu()]
    top2 = torch.topk(finite_cost, k=2, dim=1, largest=False).values
    second = torch.where(
        (top2[:, 0] - assigned).abs() < 1e-7,
        top2[:, 1],
        top2[:, 0],
    )
    margin = float(((second - assigned) / (assigned.abs() + 1e-6)).mean().item())
    return mapping, margin


def _sinkhorn_normalize(
    matrix: torch.Tensor,
    *,
    rounds: int = 20,
    eps: float = 1e-12,
) -> torch.Tensor:
    value = matrix.abs().float().clamp_min(eps)
    for _ in range(rounds):
        value = value / value.sum(dim=1, keepdim=True).clamp_min(eps)
        value = value / value.sum(dim=0, keepdim=True).clamp_min(eps)
    return value


def _stage1_sinkhorn_match(
    cipher: torch.Tensor,
    reference: torch.Tensor,
    *,
    sinkhorn_rounds: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    c_sink = _sinkhorn_normalize(cipher, rounds=sinkhorn_rounds)
    r_sink = _sinkhorn_normalize(reference, rounds=sinkhorn_rounds)

    c_row_sig = torch.nn.functional.normalize(
        torch.sort(c_sink, dim=1).values, p=2, dim=1, eps=1e-12
    )
    r_row_sig = torch.nn.functional.normalize(
        torch.sort(r_sink, dim=1).values, p=2, dim=1, eps=1e-12
    )
    row_cost = 1.0 - (c_row_sig @ r_row_sig.t())
    row_mapping, _ = _hungarian_from_cost(row_cost)


    c_in_ref_rows = c_sink.index_select(0, torch.argsort(row_mapping))
    c_col_norm = torch.nn.functional.normalize(c_in_ref_rows.t(), p=2, dim=1, eps=1e-12)
    r_col_norm = torch.nn.functional.normalize(r_sink.t(), p=2, dim=1, eps=1e-12)
    col_cost = 1.0 - (c_col_norm @ r_col_norm.t())
    col_mapping, _ = _hungarian_from_cost(col_cost)
    return row_mapping, col_mapping


def _log_ratio_residual_rmse(
    cipher: torch.Tensor,
    reference: torch.Tensor,
    row_mapping: torch.Tensor,
    col_mapping: torch.Tensor,
) -> Tuple[float, torch.Tensor, torch.Tensor, float]:
    aligned = reference.index_select(0, row_mapping).index_select(1, col_mapping)
    eps = max(float(torch.median(aligned.abs()).item()) * 1e-6, 1e-12)
    valid = (cipher.abs() > eps) & (aligned.abs() > eps)

    log_ratio = torch.zeros_like(cipher, dtype=torch.float32)
    log_ratio[valid] = torch.log(cipher.abs()[valid].float()) - torch.log(
        aligned.abs()[valid].float()
    )


    row_log = _nanmedian(log_ratio, valid, dim=1)
    col_log = _nanmedian(row_log[:, None] - log_ratio, valid, dim=0)
    row_log = _nanmedian(log_ratio + col_log[None, :], valid, dim=1)
    col_log = _nanmedian(row_log[:, None] - log_ratio, valid, dim=0)


    gauge = row_log.mean()
    row_log = row_log - gauge
    col_log = col_log - gauge

    fitted = row_log[:, None] - col_log[None, :]
    if bool(valid.any()):
        residual = (log_ratio - fitted)[valid]
        abs_res = residual.abs()
        try:
            cutoff = torch.quantile(abs_res, 0.98)
        except Exception:
            k = max(1, min(abs_res.numel(), int(round(0.98 * abs_res.numel()))))
            cutoff = torch.kthvalue(abs_res.cpu(), k).values.to(abs_res.device)
        inlier = abs_res <= cutoff
        rmse = float(torch.sqrt(torch.mean(residual[inlier].square())).item())
    else:
        rmse = float("inf")

    valid_fraction = float(valid.float().mean().item())
    return rmse, row_log, col_log, valid_fraction


def _stage2_row_cancel_cosine_refinement(
    cipher: torch.Tensor,
    reference: torch.Tensor,
    init_row_mapping: torch.Tensor,
    init_col_mapping: torch.Tensor,
    *,
    iterations: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    row_mapping = init_row_mapping.clone()
    col_mapping = init_col_mapping.clone()
    col_confidence = 0.0
    eps = 1e-12

    for _ in range(max(iterations, 1)):
        _, row_log, col_log, _ = _log_ratio_residual_rmse(
            cipher, reference, row_mapping, col_mapping
        )
        row_scale = torch.exp(row_log).clamp_min(eps)


        row_unscaled = cipher.float() / row_scale[:, None]
        c_row_aligned = torch.empty_like(row_unscaled)
        c_row_aligned[row_mapping, :] = row_unscaled


        c_col_norm = c_row_aligned / torch.linalg.norm(
            c_row_aligned, dim=0, keepdim=True
        ).clamp_min(eps)
        r_col_norm = reference.float() / torch.linalg.norm(
            reference.float(), dim=0, keepdim=True
        ).clamp_min(eps)


        col_cosine_sim = c_col_norm.t() @ r_col_norm
        col_cost = 1.0 - col_cosine_sim
        col_mapping, col_confidence = _hungarian_from_cost(col_cost)


        _, row_log, col_log, _ = _log_ratio_residual_rmse(
            cipher, reference, row_mapping, col_mapping
        )
        col_scale = torch.exp(col_log).clamp_min(eps)
        col_unscaled = cipher.float() * col_scale[None, :]
        c_col_aligned = torch.empty_like(col_unscaled)
        c_col_aligned[:, col_mapping] = col_unscaled

        c_row_norm = c_col_aligned / torch.linalg.norm(
            c_col_aligned, dim=1, keepdim=True
        ).clamp_min(eps)
        r_row_norm = reference.float() / torch.linalg.norm(
            reference.float(), dim=1, keepdim=True
        ).clamp_min(eps)
        row_cosine_sim = c_row_norm @ r_row_norm.t()
        row_cost = 1.0 - row_cosine_sim
        row_mapping, _ = _hungarian_from_cost(row_cost)

    return row_mapping, col_mapping, col_confidence


def recover_one_sided_tempo(
    cipher: torch.Tensor,
    reference: torch.Tensor,
    *,
    sinkhorn_rounds: int = 20,
    stage2_iterations: int = 2,
    calibrate_gauge_to_range: Optional[Tuple[float, float]] = (1.0, 6.0),
) -> OneSidedReductionResult:
    if cipher.shape != reference.shape or cipher.ndim != 2:
        raise ValueError("cipher and reference must be rank-2 tensors of identical shape")

    work_cipher = cipher.detach().float()
    work_ref = reference.detach().float()


    init_row_map, init_col_map = _stage1_sinkhorn_match(
        work_cipher, work_ref, sinkhorn_rounds=sinkhorn_rounds
    )
    init_rmse, _, _, _ = _log_ratio_residual_rmse(
        work_cipher, work_ref, init_row_map, init_col_map
    )


    final_row_map, final_col_map, col_conf = _stage2_row_cancel_cosine_refinement(
        work_cipher,
        work_ref,
        init_row_map,
        init_col_map,
        iterations=stage2_iterations,
    )
    final_rmse, row_log, col_log, valid_fraction = _log_ratio_residual_rmse(
        work_cipher, work_ref, final_row_map, final_col_map
    )


    if calibrate_gauge_to_range is not None:
        s_min, s_max = calibrate_gauge_to_range

        if s_max > s_min > 0:
            expected_log_mean = (
                s_max * math.log(s_max) - s_min * math.log(s_min)
            ) / (s_max - s_min) - 1.0
        else:
            expected_log_mean = math.log(max(s_min, 1e-6))
        shift = expected_log_mean - float(row_log.mean().item())
        calibrated_row_log = row_log + shift
        calibrated_col_log = col_log + shift
    else:
        calibrated_row_log = row_log
        calibrated_col_log = col_log

    row_coefficients = torch.exp(calibrated_row_log)
    col_coefficients = torch.exp(calibrated_col_log)


    scaled_cipher = work_cipher * col_coefficients.unsqueeze(0)
    one_sided_cipher = torch.empty_like(scaled_cipher)
    one_sided_cipher[:, final_col_map] = scaled_cipher

    return OneSidedReductionResult(
        one_sided_cipher=one_sided_cipher.to(dtype=cipher.dtype),
        col_mapping=final_col_map,
        initial_sinkhorn_col_mapping=init_col_map,
        col_log_coefficients=col_log,
        col_coefficients=col_coefficients,
        row_mapping=final_row_map,
        initial_sinkhorn_row_mapping=init_row_map,
        row_log_coefficients=row_log,
        row_coefficients=row_coefficients,
        initial_residual_rmse=init_rmse,
        final_residual_rmse=final_rmse,
        col_match_confidence=col_conf,
        valid_fraction=valid_fraction,
    )


def goa_row_restore_perm(
    one_sided_cipher: torch.Tensor,
    reference: torch.Tensor,
) -> Tuple[torch.Tensor, float]:
    eps = 1e-12
    c_norm = one_sided_cipher.float() / torch.linalg.norm(
        one_sided_cipher.float(), dim=1, keepdim=True
    ).clamp_min(eps)
    r_norm = reference.float() / torch.linalg.norm(
        reference.float(), dim=1, keepdim=True
    ).clamp_min(eps)

    cosine_sim = c_norm @ r_norm.t()
    cost = 1.0 - cosine_sim
    row_mapping, _ = _hungarian_from_cost(cost)
    matched_cosine = float(
        cosine_sim[torch.arange(cosine_sim.shape[0], device=cosine_sim.device), row_mapping]
        .mean()
        .item()
    )
    return row_mapping, matched_cosine


def goa_fix_factor(
    one_sided_cipher: torch.Tensor,
    reference: torch.Tensor,
    row_mapping: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    work_c = one_sided_cipher.float()
    aligned_ref = reference.float().index_select(0, row_mapping)
    row_scales = (
        work_c.std(dim=1, unbiased=False).clamp_min(1e-8)
        / aligned_ref.std(dim=1, unbiased=False).clamp_min(1e-8)
    )

    unscaled = work_c / row_scales[:, None]
    restored = torch.empty_like(unscaled)
    restored[row_mapping, :] = unscaled
    return restored.to(dtype=one_sided_cipher.dtype), row_scales


def goa_simplified_tempo_restore(
    one_sided_cipher: torch.Tensor,
    reference: torch.Tensor,
) -> GoARestoreResult:
    row_mapping, row_cosine = goa_row_restore_perm(one_sided_cipher, reference)
    restored, row_scales = goa_fix_factor(one_sided_cipher, reference, row_mapping)
    return GoARestoreResult(
        restored_weight=restored,
        row_mapping=row_mapping,
        row_coefficients=row_scales,
        row_cosine_mean=row_cosine,
    )
