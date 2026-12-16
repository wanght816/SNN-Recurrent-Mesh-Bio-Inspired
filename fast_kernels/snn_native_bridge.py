"""Native C++/AVX2 CPU & CUDA sm_89 GPU bridge for Phase 2 Recurrent Capacity SNN."""
from __future__ import annotations

import ctypes
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import torch

SNN_MAX_D = 784
SNN_MAX_H = 1024
SNN_MAX_C = 10
SNN_MAX_T = 64

KERNELS_DIR = Path(__file__).resolve().parent
import tempfile
BUILD_CACHE_DIR = Path(tempfile.gettempdir()) / "snn_capacity_fast_build_v1"


class SNNParams(ctypes.Structure):
    _fields_ = [
        ("D", ctypes.c_int32),
        ("H", ctypes.c_int32),
        ("H_pad", ctypes.c_int32),
        ("C", ctypes.c_int32),
        ("T", ctypes.c_int32),
        ("k", ctypes.c_int32),
        ("recurrent_forward_enabled", ctypes.c_int32),
        ("reset_suppressed", ctypes.c_int32),
        ("allow_self", ctypes.c_int32),
        ("encoding_mode", ctypes.c_int32),
        ("eval_encoding_mode", ctypes.c_int32),
        ("input_scale", ctypes.c_float),
        ("hidden_divisor", ctypes.c_float),
        ("output_divisor", ctypes.c_float),
        ("recurrent_divisor", ctypes.c_float),
        ("hidden_decay", ctypes.c_float),
        ("output_decay", ctypes.c_float),
        ("hidden_threshold", ctypes.c_float),
        ("output_threshold", ctypes.c_float),
        ("readout_temperature", ctypes.c_float),
        ("pre_decay", ctypes.c_float),
        ("eligibility_decay", ctypes.c_float),
        ("w_min", ctypes.c_float),
        ("w_max", ctypes.c_float),
        ("coeff", ctypes.c_float),
        ("global_reward_pos", ctypes.c_float),
        ("global_reward_neg", ctypes.c_float),
        ("correct_class_boost_on_error", ctypes.c_float),
        ("lr_in", ctypes.c_float),
        ("lr_out", ctypes.c_float),
        ("lr_rec", ctypes.c_float),
        ("beta_in", ctypes.c_float),
        ("beta_out", ctypes.c_float),
        ("beta_rec", ctypes.c_float),
        ("hidden_refractory_steps", ctypes.c_int32),
        ("hidden_adapt_jump", ctypes.c_float),
        ("hidden_adapt_decay", ctypes.c_float),
        ("out_syn_beta", ctypes.c_float),
        ("out_lateral_inh", ctypes.c_float),
        ("rec_apical_gain", ctypes.c_float),
        ("rec_apical_sat", ctypes.c_float),
        ("rec_lateral_inh", ctypes.c_float),
        ("rpe_rival_tau", ctypes.c_float),
        ("rec_ne_boost", ctypes.c_float),
        ("rec_surprise_boost", ctypes.c_float),
        ("out_rival_ltd", ctypes.c_float),
        ("out_d2_surround", ctypes.c_float),
        ("in_err_ach", ctypes.c_float),
        ("rec_oja_idle_gamma", ctypes.c_float),
        ("rec_homeo_floor", ctypes.c_float),
        ("out_urgency_hold", ctypes.c_float),
        ("ff_std_drop", ctypes.c_float),
        ("ff_std_floor", ctypes.c_float),
        ("rec_err_apical", ctypes.c_float),
        ("rec_err_recruit", ctypes.c_float),
        ("rec_signed_limit", ctypes.c_float),
        ("out_spike_target", ctypes.c_int32),
        ("max_recurrent_hops", ctypes.c_int32),
        ("use_port", ctypes.c_int32),
        ("n_spec", ctypes.c_int32),
        ("port_rec_thr_scale", ctypes.c_float),
        ("out_conflict_margin", ctypes.c_float),
        ("rpe_min_floor", ctypes.c_float),
        ("post_onset_hops", ctypes.c_int32),
        ("in_winner_spec", ctypes.c_float),
    ]


class EpochStats(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_int64),
        ("correct", ctypes.c_int64),
        ("decision_count", ctypes.c_int64),
        ("timed_decision_count", ctypes.c_int64),
        ("decision_step_sum", ctypes.c_int64),
        ("effective_step_sum", ctypes.c_int64),
        ("first_spike_tie_count", ctypes.c_int64),
        ("first_spike_exact_tie_count", ctypes.c_int64),
        ("effective_step_histogram", ctypes.c_int64 * SNN_MAX_T),
        ("decision_step_histogram", ctypes.c_int64 * SNN_MAX_T),
        ("class_decision_counts", ctypes.c_int64 * SNN_MAX_C),
        ("successful_output_update_calls", ctypes.c_int64),
        ("active_row_update_events", ctypes.c_int64),
        ("target_correction_samples", ctypes.c_int64),
        ("recurrent_current_abs_sum", ctypes.c_double),
        ("recurrent_pre_rate_sum", ctypes.c_double),
        ("loss_sum", ctypes.c_double),
        ("confidence_sum", ctypes.c_double),
        ("entropy_sum", ctypes.c_double),
        ("input_rate_sum", ctypes.c_double),
        ("output_rate_sum", ctypes.c_double),
        ("output_silent_sum", ctypes.c_double),
        ("hidden_active_sum", ctypes.c_double),
        ("hidden_mean_sum", ctypes.c_double),
        ("raw_mean_sum", ctypes.c_double),
        ("output_spikes", ctypes.c_double * SNN_MAX_C),
        ("winners", ctypes.c_double * SNN_MAX_H),
    ]


_CPU_LIB: ctypes.CDLL | None = None
_CUDA_LIB: ctypes.CDLL | None = None


def _source_hash(*paths: Path) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def load_cpu_lib() -> ctypes.CDLL:
    global _CPU_LIB
    if _CPU_LIB is not None:
        return _CPU_LIB

    BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hdr = KERNELS_DIR / "snn_common.h"
    src = KERNELS_DIR / "snn_cpu_kernel.cpp"
    tag = _source_hash(hdr, src)
    so_path = BUILD_CACHE_DIR / f"libsnn_cpu_{tag}.so"

    if not so_path.is_file():
        tmp_so = BUILD_CACHE_DIR / f"libsnn_cpu_{tag}.{os.getpid()}.so"
        gxx = shutil.which("g++") or "/usr/bin/g++"
        cmd = [
            gxx,
            "-O3",
            "-march=native",
            "-mavx2",
            "-mfma",
            "-fopenmp",
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-I{KERNELS_DIR}",
            str(src),
            "-o",
            str(tmp_so),
        ]
        subprocess.check_call(cmd)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.snn_cpu_train_epoch.argtypes = [
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
        f32_p, i32_p, i32_p, ctypes.c_int32,
        ctypes.POINTER(SNNParams), ctypes.POINTER(EpochStats),
    ]
    lib.snn_cpu_train_epoch.restype = None

    lib.snn_cpu_eval_dataset.argtypes = [
        f32_p, f32_p, f32_p, f32_p, i32_p,
        ctypes.c_int32, ctypes.POINTER(SNNParams), ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(EpochStats), i32_p, i32_p, i32_p, f32_p, i32_p,
    ]
    lib.snn_cpu_eval_dataset.restype = None

    _CPU_LIB = lib
    return lib


def find_nvcc() -> str:
    env_nvcc = os.environ.get("NVCC_BIN")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12.4/bin/nvcc", "/usr/local/cuda-12.1/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    found = shutil.which("nvcc")
    if found:
        return found
    raise RuntimeError("nvcc not found; checked /usr/local/cuda*/bin/nvcc and PATH")


def load_cuda_lib() -> ctypes.CDLL:
    global _CUDA_LIB
    if _CUDA_LIB is not None:
        return _CUDA_LIB

    BUILD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hdr = KERNELS_DIR / "snn_common.h"
    src = KERNELS_DIR / "snn_cuda_kernel.cu"
    tag = _source_hash(hdr, src)
    arch = "sm_89"
    if torch.cuda.is_available():
        maj, min_cc = torch.cuda.get_device_capability(0)
        cc_num = min(90, maj * 10 + min_cc)
        arch = f"sm_{cc_num}"
    so_path = BUILD_CACHE_DIR / f"libsnn_cuda_{arch}_{tag}.so"

    if not so_path.is_file():
        tmp_so = BUILD_CACHE_DIR / f"libsnn_cuda_{arch}_{tag}.{os.getpid()}.so"
        nvcc = find_nvcc()
        cmd = [
            nvcc,
            "-O3",
            f"-arch={arch}",
            "-std=c++17",
            "--compiler-options",
            "-fPIC,-O3",
            "-shared",
            f"-I{KERNELS_DIR}",
            str(src),
            "-o",
            str(tmp_so),
        ]
        subprocess.check_call(cmd)
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    f32_p = ctypes.POINTER(ctypes.c_float)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    void_p = ctypes.c_void_p

    lib.snn_cuda_upload_datasets.argtypes = [
        ctypes.c_int32, ctypes.c_int32, f32_p, i32_p,
        ctypes.c_int32, f32_p, i32_p, f32_p, f32_p,
    ]
    lib.snn_cuda_upload_datasets.restype = void_p

    lib.snn_cuda_free_datasets.argtypes = [void_p]
    lib.snn_cuda_free_datasets.restype = None

    lib.snn_cuda_create_arm.argtypes = [
        ctypes.POINTER(SNNParams),
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
        ctypes.c_int32, ctypes.c_int32,
    ]
    lib.snn_cuda_create_arm.restype = void_p

    lib.snn_cuda_free_arm.argtypes = [void_p]
    lib.snn_cuda_free_arm.restype = None

    lib.snn_cuda_train_epoch_multi.argtypes = [
        ctypes.POINTER(void_p), ctypes.c_int32, void_p,
        ctypes.POINTER(i32_p), ctypes.POINTER(EpochStats),
    ]
    lib.snn_cuda_train_epoch_multi.restype = None

    lib.snn_cuda_upload_weights_async.argtypes = [void_p, f32_p, f32_p, f32_p]
    lib.snn_cuda_upload_weights_async.restype = None

    lib.snn_cuda_download_weights.argtypes = [void_p, f32_p, f32_p, f32_p, f32_p]
    lib.snn_cuda_download_weights.restype = None

    lib.snn_cuda_queue_eval_slot.argtypes = [
        void_p, void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
    ]
    lib.snn_cuda_queue_eval_slot.restype = None

    lib.snn_cuda_read_eval_slot.argtypes = [
        void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(EpochStats), i32_p, i32_p, i32_p, f32_p, i32_p,
    ]
    lib.snn_cuda_read_eval_slot.restype = None

    lib.snn_cuda_sync_arm.argtypes = [void_p]
    lib.snn_cuda_sync_arm.restype = None

    _CUDA_LIB = lib
    return lib


def aligned_padded_H(H: int) -> int:
    return (H + 15) & ~15


def build_snn_params(model: Any) -> SNNParams:
    cfg = model.cfg
    if cfg.input_encoding not in ("rate", "current") or cfg.eval_input_encoding not in ("rate", "current"):
        raise ValueError("Fast native kernel supports deterministic rate/current encoding")
    if cfg.output_noise_std != 0.0:
        raise ValueError("Fast native kernel requires output_noise_std == 0.0")
    if list(cfg.norm_modes) != ["oja", "oja"] or cfg.monitor_hebb_balance:
        raise ValueError("Fast native kernel requires norm_modes=['oja','oja'] and monitor_hebb_balance=False")

    D = int(cfg.input_dim)
    H = int(cfg.hidden_dims[0])
    H_pad = aligned_padded_H(H)
    C = int(cfg.num_classes)
    T = int(cfg.num_steps)
    rounding = {"floor": math.floor, "ceil": math.ceil, "round": round}[cfg.kwta_count_mode]
    k = max(1, min(H, int(rounding(H * float(model.current_k_wta_sparsities[0])))))

    rec_div = math.sqrt(H) if cfg.recurrent_scale_by_sqrt_fan_in else 1.0
    if cfg.rec_sqrt_k_scale > 0.0 and cfg.recurrent_scale_by_sqrt_fan_in:
        rec_div = rec_div * ((float(k) / float(H)) ** (0.5 * cfg.rec_sqrt_k_scale))

    n_spec = int(round(float(H) * cfg.port_split_frac)) if cfg.port_split_frac > 0.0 else 0
    use_port = 1 if (cfg.port_split_frac > 0.0 and n_spec > 0 and 2 * n_spec < H) else 0

    p = SNNParams()
    p.D = D
    p.H = H
    p.H_pad = H_pad
    p.C = C
    p.T = T
    p.k = k
    p.recurrent_forward_enabled = 1 if cfg.recurrent_forward_enabled else 0
    p.reset_suppressed = 1 if cfg.kwta_reset_suppressed else 0
    p.allow_self = 1 if cfg.recurrent_allow_self_connections else 0
    p.encoding_mode = 0 if cfg.input_encoding == "rate" else 1
    p.eval_encoding_mode = 0 if cfg.eval_input_encoding == "rate" else 1

    p.input_scale = float(cfg.input_scale)
    p.hidden_divisor = float(math.sqrt(D) if cfg.scale_linear_by_sqrt_fan_in else 1.0)
    p.output_divisor = float(math.sqrt(H) if cfg.scale_linear_by_sqrt_fan_in else 1.0)
    p.recurrent_divisor = float(rec_div)
    p.hidden_decay = float(cfg.lif_decays[0])
    p.output_decay = float(cfg.lif_decays[1])
    p.hidden_threshold = float(cfg.lif_thresholds[0])
    p.output_threshold = float(cfg.lif_thresholds[1])
    p.readout_temperature = float(cfg.readout_temperature)

    p.pre_decay = float(math.exp(-cfg.time_step_ms / cfg.rstdp_tau_pre_ms))
    p.eligibility_decay = float(math.exp(-cfg.time_step_ms / cfg.rstdp_tau_elig_ms))
    p.w_min = float(cfg.rstdp_weight_min)
    p.w_max = float(cfg.rstdp_weight_max)
    p.coeff = float(cfg.hebb_a_plus - cfg.hebb_a_minus)
    p.global_reward_pos = float(cfg.global_reward_pos)
    p.global_reward_neg = float(cfg.global_reward_neg)
    p.correct_class_boost_on_error = float(cfg.correct_class_boost_on_error)

    p.lr_in = float(cfg.lrs[0])
    p.lr_out = float(cfg.lrs[1])
    p.lr_rec = float(cfg.recurrent_lr)
    p.beta_in = float(cfg.oja_betas[0])
    p.beta_out = float(cfg.oja_betas[1])
    p.beta_rec = float(cfg.recurrent_oja_beta)

    p.hidden_refractory_steps = int(cfg.hidden_refractory_steps)
    p.hidden_adapt_jump = float(cfg.hidden_adapt_jump)
    p.hidden_adapt_decay = float(cfg.hidden_adapt_decay)
    p.out_syn_beta = float(cfg.out_syn_beta)
    p.out_lateral_inh = float(cfg.out_lateral_inh)
    p.rec_apical_gain = float(cfg.rec_apical_gain)
    p.rec_apical_sat = float(cfg.rec_apical_sat)
    p.rec_lateral_inh = float(cfg.rec_lateral_inh)
    p.rpe_rival_tau = float(cfg.rpe_rival_tau)
    p.rec_ne_boost = float(cfg.rec_ne_boost)
    p.rec_surprise_boost = float(cfg.rec_surprise_boost)
    p.out_rival_ltd = float(cfg.out_rival_ltd)
    p.out_d2_surround = float(cfg.out_d2_surround)
    p.in_err_ach = float(cfg.in_err_ach)
    p.rec_oja_idle_gamma = float(cfg.rec_oja_idle_gamma)
    p.rec_homeo_floor = float(cfg.rec_homeo_floor)
    p.out_urgency_hold = float(cfg.out_urgency_hold)

    p.ff_std_drop = float(cfg.ff_std_drop)
    p.ff_std_floor = float(cfg.ff_std_floor)
    p.rec_err_apical = float(cfg.rec_err_apical)
    p.rec_err_recruit = float(cfg.rec_err_recruit)
    p.rec_signed_limit = float(cfg.rec_signed_limit)
    p.out_spike_target = int(cfg.out_spike_target)
    p.max_recurrent_hops = int(cfg.max_recurrent_hops)
    p.use_port = int(use_port)
    p.n_spec = int(n_spec)
    p.port_rec_thr_scale = float(cfg.port_rec_thr_scale)
    p.out_conflict_margin = float(cfg.out_conflict_margin)
    p.rpe_min_floor = float(cfg.rpe_min_floor)
    p.post_onset_hops = int(getattr(cfg, "post_onset_hops", 0))
    p.in_winner_spec = float(getattr(cfg, "in_winner_spec", 0.0))
    return p


def _alloc_aligned_f32(shape: tuple[int, ...]) -> np.ndarray:
    n_elems = int(np.prod(shape))
    raw = np.zeros(n_elems + 16, dtype=np.float32)
    offset = (64 - (raw.ctypes.data % 64)) % 64 // 4
    arr = raw[offset : offset + n_elems].reshape(shape)
    return arr


class NativeModelBuffers:
    """64-byte aligned host weight buffers mirroring HeterogeneousSNN."""

    def __init__(self, model: Any):
        self.params = build_snn_params(model)
        D, H, H_pad, C = self.params.D, self.params.H, self.params.H_pad, self.params.C

        self.W_in_T = _alloc_aligned_f32((D, H_pad))
        self.W_rec_T = _alloc_aligned_f32((H, H_pad))
        self.W_out = _alloc_aligned_f32((C, H_pad))
        self.base_b = _alloc_aligned_f32((H_pad,))
        self.rec_l1_budget = _alloc_aligned_f32((H_pad,))
        self.rec_row_l1 = _alloc_aligned_f32((H_pad,))
        self.sync_from_torch(model)

    def sync_from_torch(self, model: Any) -> None:
        H = self.params.H
        w_in = model.layers[0].weight.detach().cpu().numpy()      # [H, D]
        w_out = model.layers[1].weight.detach().cpu().numpy()     # [C, H]
        w_rec = model.recurrent_layer.weight.detach().cpu().numpy()  # [H, H] ([post, pre])
        b = model.hidden_base_b.detach().cpu().numpy()
        bud = model.recurrent_layer.l1_budget.detach().cpu().numpy()

        self.W_in_T.fill(0.0)
        self.W_rec_T.fill(0.0)
        self.W_out.fill(0.0)
        self.base_b.fill(0.0)
        self.rec_l1_budget.fill(0.0)
        self.rec_row_l1.fill(0.0)

        self.W_in_T[:, :H] = w_in.T
        self.W_rec_T[:, :H] = w_rec.T
        self.W_out[:, :H] = w_out
        self.base_b[:H] = b
        self.rec_l1_budget[:H] = bud
        self.rec_row_l1[:H] = np.abs(w_rec).sum(axis=1)

    def export_to_torch(self, model: Any) -> None:
        H = self.params.H
        with torch.no_grad():
            model.layers[0].weight.copy_(torch.from_numpy(np.ascontiguousarray(self.W_in_T[:, :H].T)))
            model.layers[1].weight.copy_(torch.from_numpy(np.ascontiguousarray(self.W_out[:, :H])))
            model.recurrent_layer.weight.copy_(torch.from_numpy(np.ascontiguousarray(self.W_rec_T[:, :H].T)))


def epoch_stats_to_dict(st: EpochStats, H: int, T: int, compact: bool = True) -> dict[str, Any]:
    total = int(st.total)
    if total <= 0:
        raise ValueError("Empty epoch statistics")

    eff_hist = [int(st.effective_step_histogram[t]) for t in range(T)]
    dec_hist = [int(st.decision_step_histogram[t]) for t in range(T)]
    cls_cnts = [int(st.class_decision_counts[c]) for c in range(SNN_MAX_C)]
    nz_eff = [i for i, c in enumerate(eff_hist) if c > 0]
    min_eff = (nz_eff[0] + 1) if nz_eff else 1
    max_eff = (nz_eff[-1] + 1) if nz_eff else 1

    p95 = None
    timed = int(st.timed_decision_count)
    if timed > 0:
        rank = math.ceil(0.95 * timed)
        csum = 0
        for t_i, cnt in enumerate(dec_hist):
            csum += cnt
            if csum >= rank:
                p95 = t_i + 1
                break

    late_start = math.floor(0.75 * T)
    late_dec_frac = sum(dec_hist[late_start:]) / total

    winners_arr = np.frombuffer(st.winners, dtype=np.float64, count=H)
    rates = winners_arr / total
    unused_frac = float((rates == 0.0).mean())

    res: dict[str, Any] = {
        "samples": total,
        "mean_abs_recurrent_current": float(st.recurrent_current_abs_sum / total),
        "recurrent_pre_mean_rate": float(st.recurrent_pre_rate_sum / total),
        "recurrent_feedback_delay_steps": 1,
        "recurrent_normalization": "per_sample_effective_steps_then_rewarded_samples",
        "activity_rate_denominator": "per_sample_effective_steps",
        "reward_timing": "fixed_window_end",
        "effective_step_histogram": eff_hist,
        "mean_effective_steps": float(st.effective_step_sum / total),
        "min_effective_steps": min_eff,
        "max_effective_steps": max_eff,
        "class_decision_counts": cls_cnts,
        "first_spike_exact_tie_fraction": float(st.first_spike_exact_tie_count / total),
        "acc": 100.0 * int(st.correct) / total,
        "decision_coverage": float(st.decision_count / total),
        "first_spike_tie_fraction": float(st.first_spike_tie_count / total),
        "mean_decision_step": (float(st.decision_step_sum / timed) if timed > 0 else None),
        "decision_step_histogram": dec_hist,
        "decision_step_p95": p95,
        "late_decision_fraction": float(late_dec_frac),
        "loss": float(st.loss_sum / total),
        "confidence": float(st.confidence_sum / total),
        "entropy": float(st.entropy_sum / total),
        "hidden_rates": [float(st.hidden_active_sum / total)],
        "hidden_means": [float(st.hidden_mean_sum / total)],
        "raw_hidden_means": [float(st.raw_mean_sum / total)],
        "spike_rates": [float(st.hidden_mean_sum / total)],
        "candidate_rates": [float(st.raw_mean_sum / total)],
        "input_mean_rate": float(st.input_rate_sum / total),
        "output_mean_spike_rate": float(st.output_rate_sum / total),
        "output_silent_sample_fraction": float(st.output_silent_sum / total),
        "output_neuron_spike_rates": [float(st.output_spikes[c] / total) for c in range(SNN_MAX_C)],
        "unused_neuron_fractions": [unused_frac],
    }
    if not compact:
        res["neuron_winner_rates"] = [rates.tolist()]
    return res
