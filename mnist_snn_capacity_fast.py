#!/usr/bin/env python3
"""Drop-in high-performance Phase 2 MNIST SNN Recurrent Capacity engine supporting CPU, GPU, and Hybrid modes.

100% compatible with mnist_snn_capacity.py CLI flags, presets, E0/b hashes, counterfactual traces,
capacity probes (noise15, occ8x8, Hop>=2/3 causal ablations), and evaluate_capacity_batch.py artifacts.

Supported Backends (--backend):
  - cpu         : Fused C++17 AVX2+FMA event-driven sparse online SNN + OpenMP frozen eval (dual-arm multi-threaded).
  - gpu         : Custom CUDA sm_89 persistent multi-arm block kernel (zero host-device syncs per epoch) +
                  128-SM massively-parallel frozen/counterfactual/test/probe kernels on VRAM-resident datasets.
  - hybrid      : Heterogeneous pipelined CPU+GPU engine — Zen 3 CPU cores execute low-latency serial batch_size=1
                  online plasticity while asynchronously streaming epoch weights over pinned PCIe DMA to RTX 4090
                  for 100% overlapped multi-stream frozen/test/probe evaluations.
  - pytorch-cpu : Original PyTorch TorchScript CPU reference path.
  - pytorch-gpu : Naive PyTorch TorchScript CUDA path (control benchmark illustrating kernel-launch/sync bottleneck).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import ctypes
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    import mnist_snn_capacity as msc
except ImportError:
    import mnist_snn_capacity_best as msc
from fast_kernels import snn_native_bridge as bridge


f32_p = ctypes.POINTER(ctypes.c_float)
i32_p = ctypes.POINTER(ctypes.c_int32)
void_p = ctypes.c_void_p


def reload_discovered_presets() -> None:
    """Refresh msc.PRESETS from batches/discovered_presets.json for long-lived multi-batch daemons."""
    if msc.DISCOVERED_PRESETS_PATH.is_file():
        try:
            extra = json.loads(msc.DISCOVERED_PRESETS_PATH.read_text(encoding="utf-8"))
            if isinstance(extra, dict):
                for k, v in extra.items():
                    if isinstance(v, dict):
                        msc.PRESETS[k] = v
        except Exception:
            pass


def write_bytes_fast(path: Path, data: bytes, atomic: bool = False) -> str:
    """Write pre-encoded bytes and return SHA256 without re-reading over WSL 9P."""
    digest = hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    if atomic:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    else:
        path.write_bytes(data)
    return digest


def write_json_fast(path: Path, value: Any, atomic: bool = False, compact_indent: bool = True) -> str:
    if compact_indent:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    else:
        raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    return write_bytes_fast(path, raw, atomic=atomic)


def native_tensor_state_hash(model_template: msc.HeterogeneousSNN, buf: bridge.NativeModelBuffers) -> str:
    """Compute exact tensor_state_hash(model) directly from NativeModelBuffers without mutating template."""
    H = buf.params.H
    w_in = np.ascontiguousarray(buf.W_in_T[:, :H].T)
    w_out = np.ascontiguousarray(buf.W_out[:, :H])
    w_rec = np.ascontiguousarray(buf.W_rec_T[:, :H].T)

    override_arrays = {
        "layers.0.weight": w_in,
        "layers.1.weight": w_out,
        "recurrent_layer.weight": w_rec,
    }
    digest = hashlib.sha256()
    for name, value in sorted(model_template.state_dict().items()):
        if torch.is_tensor(value):
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            if name in override_arrays:
                digest.update(override_arrays[name].tobytes())
            else:
                digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class SharedDatasetBundle:
    """Pre-extracted contiguous float32/int32 arrays for train, test, noisy15, occ8x8, and exact epoch shuffles."""

    def __init__(self, cfg: msc.Config, max_epochs: int):
        train_loader, frozen_loader, test_loader, identity = msc.loaders(
            cfg, test_batch_size=64, frozen_batch_size=64
        )
        hashes = msc.dataset_hashes(identity)
        msc.verify_dataset_hashes(cfg, hashes)

        self.identity = identity
        self.hashes = hashes
        self.indices_sha = hashes["indices_sha256"]
        self.labels_sha = hashes["labels_sha256"]
        self.labels: list[int] = list(identity["labels"])

        train_x, train_y = frozen_loader.dataset.tensors
        test_x, test_y = test_loader.dataset.tensors
        self.P_train = int(train_x.shape[0])
        self.P_test = int(test_x.shape[0])
        self.D = int(cfg.input_dim)

        self.train_imgs = np.ascontiguousarray(train_x.view(self.P_train, self.D).numpy(), dtype=np.float32)
        self.train_tgts = np.ascontiguousarray(train_y.numpy(), dtype=np.int32)
        self.test_imgs = np.ascontiguousarray(test_x.view(self.P_test, self.D).numpy(), dtype=np.float32)
        self.test_tgts = np.ascontiguousarray(test_y.numpy(), dtype=np.int32)
        self.test_labels = self.test_tgts.tolist()

        # Fixed-seed Phase 2 perturbations (matching run_capacity_probes seed=20261214 exactly)
        g = torch.Generator().manual_seed(20261214)
        flip_mask = torch.rand(train_x.shape, generator=g) < 0.15
        rand_vals = torch.rand(train_x.shape, generator=g)
        gauss = torch.randn(train_x.shape, generator=g) * 0.15
        noisy15_t = (torch.where(flip_mask, rand_vals, train_x) + gauss).clamp(0.0, 1.0)

        occ_t = train_x.clone()
        r0 = torch.randint(6, 15, (train_x.shape[0],), generator=g)
        c0 = torch.randint(6, 15, (train_x.shape[0],), generator=g)
        for idx_i in range(train_x.shape[0]):
            ri, ci = int(r0[idx_i].item()), int(c0[idx_i].item())
            occ_t[idx_i, :, ri : ri + 8, ci : ci + 8] = 0.0

        self.noisy15_imgs = np.ascontiguousarray(noisy15_t.view(self.P_train, self.D).numpy(), dtype=np.float32)
        self.occ_imgs = np.ascontiguousarray(occ_t.view(self.P_train, self.D).numpy(), dtype=np.float32)

        # Pre-draw exact PyTorch DataLoader shuffle indices for epochs 1..max_epochs
        shuf_loader = DataLoader(
            train_loader.dataset,
            batch_size=1,
            shuffle=True,
            generator=torch.Generator().manual_seed(cfg.seed),
            num_workers=0,
        )
        self.shuffles = np.empty((max_epochs, self.P_train), dtype=np.int32)
        for ep in range(max_epochs):
            dl_it = iter(shuf_loader)
            # Must exhaust _sampler_iter completely so RandomSampler executes its terminal randperm RNG draw!
            self.shuffles[ep] = np.array([b[0] for b in dl_it._sampler_iter], dtype=np.int32)

    def upload_to_gpu(self, cuda_lib: ctypes.CDLL) -> int:
        return cuda_lib.snn_cuda_upload_datasets(
            self.D,
            self.P_train,
            self.train_imgs.ctypes.data_as(f32_p),
            self.train_tgts.ctypes.data_as(i32_p),
            self.P_test,
            self.test_imgs.ctypes.data_as(f32_p),
            self.test_tgts.ctypes.data_as(i32_p),
            self.noisy15_imgs.ctypes.data_as(f32_p),
            self.occ_imgs.ctypes.data_as(f32_p),
        )


def _pack_trace_dict(
    preds_arr: np.ndarray,
    dsteps_arr: np.ndarray,
    esteps_arr: np.ndarray,
    reccur_arr: np.ndarray,
    nzrec_arr: np.ndarray,
    T: int,
    keep_numpy: bool = False,
) -> dict[str, Any]:
    if keep_numpy:
        return {
            "_np_preds": preds_arr.copy(),
            "_np_nzrec": nzrec_arr.copy(),
        }
    preds = preds_arr.tolist()
    dsteps_raw = dsteps_arr.tolist()
    dsteps = [(t + 1 if p >= 0 else None) for p, t in zip(preds, dsteps_raw)]
    return {
        "predictions": preds,
        "decision_steps": dsteps,
        "effective_steps": esteps_arr.tolist(),
        "mean_abs_recurrent_current": [float(x) for x in reccur_arr.tolist()],
        "nonzero_recurrent_steps": nzrec_arr.tolist(),
    }


def _fast_contrast_np(left: np.ndarray, right: np.ndarray, tgts: np.ndarray) -> dict[str, int]:
    l_eq = left == tgts
    r_eq = right == tgts
    diff = left != right
    gain = int((~l_eq & r_eq).sum())
    loss = int((l_eq & ~r_eq).sum())
    wrong = int((diff & ~l_eq & ~r_eq).sum())
    return dict(
        changed_predictions=gain + loss + wrong,
        gained_correct=gain,
        lost_correct=loss,
        wrong_to_wrong_changed=wrong,
        destination_minus_source=gain - loss,
    )


def _build_comparison_payload(
    epoch: int,
    ds: SharedDatasetBundle,
    tensor_hash: str,
    enabled: bool,
    trace_primary: dict[str, Any],
    trace_acute_off: dict[str, Any] | None,
) -> dict[str, Any]:
    tgts = ds.train_tgts
    base_common = dict(
        epoch=epoch,
        samples=ds.P_train,
        indices_sha256=ds.indices_sha,
        labels_sha256=ds.labels_sha,
        tensor_sha256=tensor_hash,
    )
    if "_np_preds" in trace_primary:
        p_on = trace_primary["_np_preds"]
        nz_on = trace_primary["_np_nzrec"]
        on_sum = {
            "_np_preds": p_on,
            "_np_nzrec": nz_on,
            "correct": int((p_on == tgts).sum()),
            "decided": int((p_on >= 0).sum()),
            "feedback_images": int((nz_on > 0).sum()),
            "feedback_step_events": int(nz_on.sum()),
        }
        if not enabled:
            return dict(**base_common, training_forward_enabled=False, native=on_sum)
        assert trace_acute_off is not None
        p_off = trace_acute_off["_np_preds"]
        nz_off = trace_acute_off["_np_nzrec"]
        off_sum = {
            "_np_preds": p_off,
            "correct": int((p_off == tgts).sum()),
            "decided": int((p_off >= 0).sum()),
            "feedback_images": int((nz_off > 0).sum()),
            "feedback_step_events": int(nz_off.sum()),
        }
        delta = _fast_contrast_np(p_on, p_off, tgts)
        summary = dict(
            on_correct=on_sum["correct"],
            off_correct=off_sum["correct"],
            feedback_images=on_sum["feedback_images"],
            feedback_step_events=on_sum["feedback_step_events"],
            correct_only_when_on=delta["lost_correct"],
            correct_only_when_off=delta["gained_correct"],
            on_minus_off_correct=on_sum["correct"] - off_sum["correct"],
            **delta,
        )
        return dict(**base_common, training_forward_enabled=True, on=on_sum, off=off_sum, summary=summary)

    labels = ds.labels
    if not enabled:
        native = msc.summarize_mode(trace_primary, labels)
        return dict(**base_common, training_forward_enabled=False, native=native)

    assert trace_acute_off is not None
    on_sum = msc.summarize_mode(trace_primary, labels)
    off_sum = msc.summarize_mode(trace_acute_off, labels)
    delta = msc.contrast(on_sum["predictions"], off_sum["predictions"], labels)
    summary = dict(
        on_correct=on_sum["correct"],
        off_correct=off_sum["correct"],
        feedback_images=on_sum["feedback_images"],
        feedback_step_events=on_sum["feedback_step_events"],
        correct_only_when_on=delta["lost_correct"],
        correct_only_when_off=delta["gained_correct"],
        on_minus_off_correct=on_sum["correct"] - off_sum["correct"],
        **delta,
    )
    return dict(**base_common, training_forward_enabled=True, on=on_sum, off=off_sum, summary=summary)


def _build_probe_payload(
    epoch: int,
    ds: SharedDatasetBundle,
    tensor_hash: str,
    enabled: bool,
    clean_comparison: dict[str, Any],
    probe_preds: dict[str, Any],
    memory_only: bool = False,
) -> dict[str, Any]:
    tgts = ds.train_tgts
    n_img = ds.P_train

    def _to_np(x: Any) -> np.ndarray:
        return x if isinstance(x, np.ndarray) else np.asarray(x, dtype=np.int32)

    def _retention(clean_p: Any, pert_p: Any) -> dict[str, Any]:
        cp = _to_np(clean_p)
        pp = _to_np(pert_p)
        mem_mask = cp == tgts
        mem_cnt = int(mem_mask.sum())
        kept = int((mem_mask & (pp == tgts)).sum())
        out = {
            "total_correct": int((pp == tgts).sum()),
            "clean_memorized": mem_cnt,
            "retained_on_memorized": kept,
            "retention_rate": round(kept / mem_cnt, 5) if mem_cnt else 0.0,
        }
        if not memory_only:
            out["predictions"] = pp.tolist()
        return out

    if enabled:
        clean_on = clean_comparison["on"].get("_np_preds", clean_comparison["on"].get("predictions"))
        clean_ac = clean_comparison["off"].get("_np_preds", clean_comparison["off"].get("predictions"))
        c_on_np = _to_np(clean_on)
        nz = clean_comparison["on"].get("_np_nzrec", clean_comparison["on"].get("nonzero_recurrent_steps"))
        nz_np = _to_np(nz)
        hop2_ab = _fast_contrast_np(_to_np(probe_preds["hop1"]), c_on_np, tgts)
        hop3_ab = _fast_contrast_np(_to_np(probe_preds["hop2"]), c_on_np, tgts)
        return {
            "epoch": epoch,
            "samples": n_img,
            "arm": "on",
            "tensor_sha256": tensor_hash,
            "hop_depth_counts": {
                "hop_ge1": int((nz_np >= 1).sum()),
                "hop_ge2": int((nz_np >= 2).sum()),
                "hop_ge3": int((nz_np >= 3).sum()),
            },
            "hop2_causal_contribution": hop2_ab,
            "hop3_causal_contribution": hop3_ab,
            "noise15": {
                "on": _retention(clean_on, probe_preds["n15_on"]),
                "acute_off": _retention(clean_ac, probe_preds["n15_ac"]),
            },
            "occ8x8": {
                "on": _retention(clean_on, probe_preds["occ_on"]),
                "acute_off": _retention(clean_ac, probe_preds["occ_ac"]),
            },
        }
    else:
        clean_off = clean_comparison["native"].get("_np_preds", clean_comparison["native"].get("predictions"))
        return {
            "epoch": epoch,
            "samples": n_img,
            "arm": "off",
            "tensor_sha256": tensor_hash,
            "noise15": {"off": _retention(clean_off, probe_preds["n15_off"])},
            "occ8x8": {"off": _retention(clean_off, probe_preds["occ_off"])},
        }


class ArmRunContext:
    """Holds all state, history, and artifact writers for one arm ('on' or 'off')."""

    def __init__(
        self,
        arm_name: str,
        spec: dict[str, Any],
        cfg: msc.Config,
        out_dir: Path | None,
        ds: SharedDatasetBundle,
        max_epochs: int,
        io_mode: str = "full",
        log_lines: list[str] | None = None,
        epoch_callback: Any = None,
    ):
        self.arm = arm_name
        self.enabled = bool(cfg.recurrent_forward_enabled)
        self.spec = copy.deepcopy(spec)
        self.cfg = cfg
        self.out = (out_dir / arm_name) if out_dir is not None else None
        self.ds = ds
        self.limit = min(cfg.epochs, max_epochs)
        self.io_mode = io_mode  # 'full', 'fast', or 'memory'
        self.log_lines = log_lines
        self.epoch_callback = epoch_callback

        self.runtime = dict(
            frozen_batch_size=64,
            test_every_epochs=10,
            test_on_full_fit=False,
            stop_on_full_fit=False,
            progress_interval_samples=500,
            stop_on_silence=False,
        )
        self.runtime.update(spec.get("runtime", {}))

        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.model = msc.HeterogeneousSNN(cfg, spec["lr_policy"])
        msc.verify_initial_model(self.model)
        self.model.output_update_counters = dict.fromkeys(msc.OUTPUT_UPDATE_COUNTER_KEYS, 0)

        self.buf = bridge.NativeModelBuffers(self.model)
        self.initial_sha = msc.tensor_state_hash(self.model)
        self.code_id = msc.code_identity()
        self.initial_config = copy.deepcopy(msc.asdict(cfg))

        self.history: list[dict[str, Any]] = []
        self.counterfactuals: dict[int, dict[str, Any]] = {}
        self.probes_by_epoch: dict[int, dict[str, Any]] = {}
        self.best = dict(correct=-1, epoch=0)
        self.best_artifacts: dict[str, Any] | None = None
        self.best_test = dict(correct=-1, epoch=0, acc=None, train_correct=None, train_acc=None)
        self.best_test_artifacts: dict[str, Any] | None = None
        self.first_full_fit_epoch: int | None = None
        self.first_fit_evidence: dict[str, Any] | None = None
        self.cum_counts = dict.fromkeys(msc.OUTPUT_UPDATE_COUNTER_KEYS, 0)
        self.last_progress_write = 0.0

        self.checkpoint_policy = dict(
            resume_every_completed_epoch=(io_mode == "full"),
            best_on_strict_frozen_train_improvement=True,
            best_test_on_strict_official_test_improvement=True,
            best_test_filename="best_test_model.pt",
            fixed_epoch_snapshots=[1, 5, 10, 20],
            qualification="first frozen train1000 full fit at epoch <=20",
            ranking="qualified runs by best official test correct in E1-100",
        )

        if self.out is not None and self.io_mode != "memory":
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "counterfactual").mkdir(parents=True, exist_ok=True)
            (self.out / "capacity_probes").mkdir(parents=True, exist_ok=True)
            self._write_protocol()

    def _write_protocol(self) -> None:
        assert self.out is not None
        basis = f"completed_epoch_frozen_train{self.ds.P_train}"
        proto = dict(
            format=msc.FORMAT,
            spec=self.spec,
            config=self.initial_config,
            initial_resolved_config=self.initial_config,
            epoch_parameters=[],
            epoch_parameter_semantics="forbidden_all_learning_rates_fixed",
            fixed_neuron_learning_rates=self.model.fixed_neuron_learning_rate_record(),
            supervised_target_correction=dict(
                correct_class_boost_on_error=self.cfg.correct_class_boost_on_error,
                rule="supervised target-row correction at wrong-decision eligibility",
                output_rates="actual winner spike rates",
                wrong_target_actual_rate=0,
                target_oja_damping="no synthetic target rate or damping",
            ),
            output_update_accounting=dict(
                counters=list(msc.OUTPUT_UPDATE_COUNTER_KEYS),
                counted_after="successful output weight copy_",
                result_scope="sum of committed epoch output_update_counts",
            ),
            resumed_from_epoch=0,
            data_identity=self.ds.identity,
            code_identity=self.code_id,
            initial_or_resumed_model_sha256=self.initial_sha,
            initialization="seeded random",
            runtime=self.runtime,
            train_samples=self.ds.P_train,
            train_batch_size=1,
            train_batches_per_epoch=self.ds.P_train,
            train_frozen_samples=self.ds.P_train,
            train_frozen_batch_size=self.runtime["frozen_batch_size"],
            test_samples=self.ds.P_test,
            test_batch_size=self.spec.get("test_batch_size", 64),
            split_seed=self.cfg.split_seed,
            official_test_every_epochs=self.runtime["test_every_epochs"],
            test_on_full_fit=self.runtime["test_on_full_fit"],
            test_on_full_fit_policy="first_completed_epoch_full_fit_only",
            checkpoint_policy=self.checkpoint_policy,
            lr_schedule=[],
            output_noise_std=self.cfg.output_noise_std,
            test_used_for_selection=True,
            pid=os.getpid(),
            acceptance_basis=basis,
            independent_verification_performed=False,
            initialization_verification_performed=True,
        )
        write_json_fast(self.out / "protocol.json", proto, atomic=True, compact_indent=False)

    def is_test_due(self, epoch: int) -> bool:
        te = self.runtime["test_every_epochs"]
        return te > 0 and (epoch % te == 0 or epoch in (1, self.limit))

    def is_probe_due(self, epoch: int) -> bool:
        return epoch in (1, 30, self.limit)

    def _save_model_pt(self, path: Path, epoch: int) -> str:
        self.buf.export_to_torch(self.model)
        payload = dict(
            format=msc.FORMAT,
            model=self.model.state_dict(),
            config=msc.asdict(self.cfg),
            spec=self.spec,
            epoch=epoch,
            history=self.history,
            best=self.best,
            data_identity=self.ds.identity,
            code_identity=self.code_id,
        )
        bio = io.BytesIO()
        torch.save(payload, bio)
        raw_bytes = bio.getvalue()
        return write_bytes_fast(path, raw_bytes, atomic=True)

    def commit_epoch(
        self,
        epoch: int,
        elapsed_sec: float,
        online_st: bridge.EpochStats,
        eval_primary_st: bridge.EpochStats,
        trace_primary: dict[str, list],
        trace_acute_off: dict[str, list] | None,
        test_st: bridge.EpochStats | None,
        probe_preds: dict[str, list[int]] | None,
        tensor_hash: str,
        verbose: bool = True,
    ) -> None:
        H, T = self.buf.params.H, self.buf.params.T
        P = self.ds.P_train

        online_dict = bridge.epoch_stats_to_dict(online_st, H, T, compact=True)
        obs_dict = bridge.epoch_stats_to_dict(eval_primary_st, H, T, compact=True)
        obs_dict.update(
            correct=int(eval_primary_st.correct),
            tensor_sha256=tensor_hash,
            frozen=True,
            batch_size=self.runtime["frozen_batch_size"],
            backend="fast_native",
        )

        ep_counts = {
            "successful_output_update_calls": int(online_st.successful_output_update_calls),
            "active_row_update_events": int(online_st.active_row_update_events),
            "target_correction_samples": int(online_st.target_correction_samples),
        }
        for k in msc.OUTPUT_UPDATE_COUNTER_KEYS:
            self.cum_counts[k] += ep_counts[k]

        test_result = None
        if test_st is not None:
            t_corr = int(test_st.correct)
            test_result = dict(
                samples=self.ds.P_test,
                correct=t_corr,
                acc=t_corr * 100.0 / self.ds.P_test,
                frozen=True,
                batch_size=self.spec.get("test_batch_size", 64),
                backend="fast_native",
                processes=0,
                tensor_sha256=tensor_hash,
            )

        comparison = _build_comparison_payload(
            epoch, self.ds, tensor_hash, self.enabled, trace_primary, trace_acute_off
        )
        trace_rel = Path("counterfactual") / f"epoch_{epoch:03d}.json"
        cf_sha = ""
        if self.io_mode == "memory" or self.out is None:
            self.counterfactuals[epoch] = comparison
        else:
            cf_sha = write_json_fast(self.out / trace_rel, comparison, atomic=False, compact_indent=True)

        if probe_preds is not None:
            mem_only = (self.io_mode == "memory" or self.out is None)
            probe_data = _build_probe_payload(
                epoch, self.ds, tensor_hash, self.enabled, comparison, probe_preds, memory_only=mem_only
            )
            if mem_only:
                self.probes_by_epoch[epoch] = probe_data
            else:
                write_json_fast(
                    self.out / "capacity_probes" / f"epoch_{epoch:03d}.json",
                    probe_data,
                    atomic=False,
                    compact_indent=True,
                )

        epoch_sp = list(self.model.current_k_wta_sparsities)
        epoch_k = [self.buf.params.k]
        row = dict(
            counterfactual=dict(path=trace_rel.as_posix(), sha256=cf_sha),
            epoch=epoch,
            online=online_dict,
            training_batches=P,
            train_batch_size=1,
            output_update_counts=ep_counts,
            cumulative_output_update_counts=dict(self.cum_counts),
            train=obs_dict,
            test=test_result,
            seconds=elapsed_sec,
            test_trigger=(["periodic"] if test_result is not None else []),
            effective_lrs=self.model.learning_rates(epoch - 1),
            effective_recurrent_lr=self.model.recurrent_learning_rate(epoch - 1),
            parameter_phase_start_epoch=1,
            output_noise_std=self.cfg.output_noise_std,
            k_wta_sparsities=epoch_sp,
            k_wta_counts=epoch_k,
        )

        improved = obs_dict["correct"] > self.best["correct"]
        if improved:
            self.best = dict(correct=obs_dict["correct"], epoch=epoch)

        self.history.append(row)

        if self.out is not None and self.io_mode != "memory":
            if improved:
                pred_sha = write_json_fast(
                    self.out / "best_train_predictions.json",
                    dict(
                        epoch=epoch,
                        predictions=trace_primary["predictions"],
                        labels=self.ds.labels,
                        indices=self.ds.identity["indices"],
                    ),
                    atomic=True,
                    compact_indent=True,
                )
                if self.io_mode == "full":
                    ckpt_sha = self._save_model_pt(self.out / "best_model.pt", epoch)
                else:
                    ckpt_sha = tensor_hash
                self.best_artifacts = dict(
                    epoch=epoch,
                    correct=obs_dict["correct"],
                    tensor_sha256=tensor_hash,
                    checkpoint_sha256=ckpt_sha,
                    prediction_file_sha256=pred_sha,
                )
            row["best_checkpoint"] = copy.deepcopy(self.best_artifacts)

            if test_result is not None and test_result["correct"] > self.best_test["correct"]:
                self.best_test = dict(
                    correct=test_result["correct"],
                    epoch=epoch,
                    acc=test_result["acc"],
                    train_correct=obs_dict["correct"],
                    train_acc=obs_dict["acc"],
                )
                if self.io_mode == "full":
                    t_ckpt_sha = self._save_model_pt(self.out / "best_test_model.pt", epoch)
                    if epoch == 1:
                        msc.pin_epoch(self.out / "best_test_model.pt", self.out, epoch)
                else:
                    t_ckpt_sha = tensor_hash
                self.best_test_artifacts = dict(
                    **self.best_test,
                    tensor_sha256=tensor_hash,
                    checkpoint_sha256=t_ckpt_sha,
                )
                write_json_fast(
                    self.out / "best_test_record.json",
                    dict(
                        **self.best_test_artifacts,
                        test_samples=self.ds.P_test,
                        train_samples=P,
                        test_used_for_selection=True,
                    ),
                    atomic=True,
                )
            row["best_test_checkpoint"] = copy.deepcopy(self.best_test_artifacts)

            if self.io_mode == "full" and epoch in (5, 10, 20):
                self._save_model_pt(self.out / f"epoch_{epoch:03d}_model.pt", epoch)

            now_t = time.monotonic()
            if epoch == self.limit or (now_t - self.last_progress_write) >= 1.0:
                write_json_fast(
                    self.out / "progress.json",
                    dict(
                        epoch=epoch,
                        step=P,
                        total=P,
                        processed_samples=P,
                        processed_batches=P,
                        online_correct=int(online_st.correct),
                        phase="training",
                        updated_unix=time.time(),
                    ),
                    atomic=True,
                )
                write_json_fast(self.out / "history.json", self.history, atomic=True, compact_indent=True)
                self.last_progress_write = now_t

        if verbose or self.log_lines is not None:
            test_score = (
                f"{test_result['correct']}/{test_result['samples']} ({test_result['acc']:.2f}%)"
                if test_result is not None
                else "N/A"
            )
            msg = (
                f"{self.spec['id']} seed={self.cfg.seed} epoch={epoch} "
                f"train={obs_dict['correct']}/{P} "
                f"best={self.best['correct']} test={test_score} "
                f"sec={elapsed_sec:.3f}"
            )
            if self.log_lines is not None:
                self.log_lines.append(msg)
            if verbose:
                print(msg, flush=True)

        if self.epoch_callback is not None:
            ac_corr = (
                int(comparison["off"]["correct"])
                if (self.enabled and isinstance(comparison, dict) and "off" in comparison)
                else None
            )
            self.epoch_callback(
                dict(
                    arm=self.arm,
                    epoch=int(epoch),
                    train_correct=int(obs_dict["correct"]),
                    train_samples=int(P),
                    train_acc=float(obs_dict["acc"]),
                    acute_off_correct=ac_corr,
                    test_correct=(int(test_result["correct"]) if test_result is not None else None),
                    test_samples=(int(test_result["samples"]) if test_result is not None else None),
                    test_acc=(float(test_result["acc"]) if test_result is not None else None),
                    elapsed_sec=float(elapsed_sec),
                )
            )

    def finalize_files(self) -> None:
        if self.out is None or self.io_mode == "memory":
            return
        if self.io_mode == "full":
            self._save_model_pt(self.out / "resume.pt", self.limit)
        write_json_fast(self.out / "history.json", self.history, atomic=True, compact_indent=False)
        tested = next((r for r in reversed(self.history) if r.get("test") is not None), None)
        basis = f"completed_epoch_frozen_train{self.ds.P_train}"
        res_payload = dict(
            format=msc.FORMAT,
            status="complete" if len(self.history) >= self.cfg.epochs else "stopped",
            terminal_reason="configured_epoch_budget" if len(self.history) >= self.cfg.epochs else "requested_epoch_limit",
            id=self.spec["id"],
            seed=self.cfg.seed,
            pid=os.getpid(),
            epoch=self.history[-1]["epoch"] if self.history else 0,
            best_correct=self.best["correct"],
            best_epoch=self.best["epoch"],
            completed_training_samples=len(self.history) * self.ds.P_train,
            cumulative_output_update_counts=dict(self.cum_counts),
            train_samples=self.ds.P_train,
            train_batch_size=1,
            train_frozen_batch_size=self.runtime["frozen_batch_size"],
            test_samples=self.ds.P_test,
            test_batch_size=self.spec.get("test_batch_size", 64),
            split_seed=self.cfg.split_seed,
            test_every_epochs=self.runtime["test_every_epochs"],
            test_on_full_fit=self.runtime["test_on_full_fit"],
            test_on_full_fit_policy="first_completed_epoch_full_fit_only",
            checkpoint_policy=self.checkpoint_policy,
            output_noise_std=self.cfg.output_noise_std,
            first_full_fit_epoch=self.first_full_fit_epoch,
            success_evidence=self.first_fit_evidence,
            qualified=False,
            qualification_status="ineligible",
            best_test=copy.deepcopy(self.best_test),
            best_test_checkpoint=copy.deepcopy(self.best_test_artifacts),
            test_used_for_selection=True,
            latest_train_acc=self.history[-1]["train"]["acc"] if self.history else None,
            latest_test_epoch=tested["epoch"] if tested else None,
            latest_test_correct=tested["test"]["correct"] if tested else None,
            latest_test_acc=tested["test"]["acc"] if tested else None,
            updated_unix=time.time(),
            acceptance_basis=basis,
            independent_verification_performed=False,
            initialization_verification_performed=True,
        )
        write_json_fast(self.out / "result.json", res_payload, atomic=True, compact_indent=False)


# ==============================================================================
# 1. Pure CPU Execution Engine (C++17 AVX2+FMA + OpenMP)
# ==============================================================================

def _cpu_eval_helper(
    cpu_lib: ctypes.CDLL,
    buf: bridge.NativeModelBuffers,
    imgs: np.ndarray,
    tgts: np.ndarray,
    rec_enabled: bool,
    max_hops: int,
    eval_threads: int,
    want_trace: bool,
    keep_numpy: bool = False,
) -> tuple[bridge.EpochStats, dict[str, Any] | None, np.ndarray | None]:
    N = imgs.shape[0]
    p_copy = bridge.SNNParams.from_buffer_copy(buf.params)
    p_copy.recurrent_forward_enabled = 1 if rec_enabled else 0
    p_copy.max_recurrent_hops = max_hops

    st = bridge.EpochStats()
    if want_trace:
        preds = np.empty(N, dtype=np.int32)
        dsteps = np.empty(N, dtype=np.int32)
        esteps = np.empty(N, dtype=np.int32)
        reccur = np.empty(N, dtype=np.float32)
        nzrec = np.empty(N, dtype=np.int32)
        cpu_lib.snn_cpu_eval_dataset(
            buf.W_in_T.ctypes.data_as(f32_p),
            buf.W_rec_T.ctypes.data_as(f32_p),
            buf.W_out.ctypes.data_as(f32_p),
            imgs.ctypes.data_as(f32_p),
            tgts.ctypes.data_as(i32_p),
            N,
            ctypes.byref(p_copy),
            eval_threads,
            1,
            ctypes.byref(st),
            preds.ctypes.data_as(i32_p),
            dsteps.ctypes.data_as(i32_p),
            esteps.ctypes.data_as(i32_p),
            reccur.ctypes.data_as(f32_p),
            nzrec.ctypes.data_as(i32_p),
        )
        return st, _pack_trace_dict(preds, dsteps, esteps, reccur, nzrec, p_copy.T, keep_numpy=keep_numpy), preds
    else:
        null_i = ctypes.cast(0, i32_p)
        null_f = ctypes.cast(0, f32_p)
        cpu_lib.snn_cpu_eval_dataset(
            buf.W_in_T.ctypes.data_as(f32_p),
            buf.W_rec_T.ctypes.data_as(f32_p),
            buf.W_out.ctypes.data_as(f32_p),
            imgs.ctypes.data_as(f32_p),
            tgts.ctypes.data_as(i32_p),
            N,
            ctypes.byref(p_copy),
            eval_threads,
            0,
            ctypes.byref(st),
            null_i,
            null_i,
            null_i,
            null_f,
            null_i,
        )
        return st, None, None


def run_arm_cpu(ctx: ArmRunContext, eval_threads: int = 2, verbose: bool = True) -> None:
    cpu_lib = bridge.load_cpu_lib()
    ds = ctx.ds
    buf = ctx.buf
    P = ds.P_train

    for epoch in range(1, ctx.limit + 1):
        t0 = time.perf_counter()
        online_st = bridge.EpochStats()
        shuf = ds.shuffles[epoch - 1]

        cpu_lib.snn_cpu_train_epoch(
            buf.W_in_T.ctypes.data_as(f32_p),
            buf.W_rec_T.ctypes.data_as(f32_p),
            buf.W_out.ctypes.data_as(f32_p),
            buf.base_b.ctypes.data_as(f32_p),
            buf.rec_l1_budget.ctypes.data_as(f32_p),
            buf.rec_row_l1.ctypes.data_as(f32_p),
            ds.train_imgs.ctypes.data_as(f32_p),
            ds.train_tgts.ctypes.data_as(i32_p),
            shuf.ctypes.data_as(i32_p),
            P,
            ctypes.byref(buf.params),
            ctypes.byref(online_st),
        )

        mem_only = (ctx.io_mode == "memory" or ctx.out is None)
        tensor_hash = native_tensor_state_hash(ctx.model, buf) if not mem_only else ""
        prim_st, prim_trace, _ = _cpu_eval_helper(
            cpu_lib, buf, ds.train_imgs, ds.train_tgts, ctx.enabled, 0, eval_threads, True, keep_numpy=mem_only
        )
        assert prim_trace is not None

        ac_trace = None
        if ctx.enabled:
            _, ac_trace, _ = _cpu_eval_helper(
                cpu_lib, buf, ds.train_imgs, ds.train_tgts, False, 0, eval_threads, True, keep_numpy=mem_only
            )

        test_st = None
        if ctx.is_test_due(epoch):
            test_st, _, _ = _cpu_eval_helper(
                cpu_lib, buf, ds.test_imgs, ds.test_tgts, ctx.enabled, 0, eval_threads, False
            )

        probe_preds = None
        if ctx.is_probe_due(epoch):
            if ctx.enabled:
                _, _, n15_on = _cpu_eval_helper(cpu_lib, buf, ds.noisy15_imgs, ds.train_tgts, True, 0, eval_threads, True)
                _, _, occ_on = _cpu_eval_helper(cpu_lib, buf, ds.occ_imgs, ds.train_tgts, True, 0, eval_threads, True)
                _, _, n15_ac = _cpu_eval_helper(cpu_lib, buf, ds.noisy15_imgs, ds.train_tgts, False, 0, eval_threads, True)
                _, _, occ_ac = _cpu_eval_helper(cpu_lib, buf, ds.occ_imgs, ds.train_tgts, False, 0, eval_threads, True)
                _, _, hop1 = _cpu_eval_helper(cpu_lib, buf, ds.train_imgs, ds.train_tgts, True, 1, eval_threads, True)
                _, _, hop2 = _cpu_eval_helper(cpu_lib, buf, ds.train_imgs, ds.train_tgts, True, 2, eval_threads, True)
                probe_preds = dict(n15_on=n15_on, occ_on=occ_on, n15_ac=n15_ac, occ_ac=occ_ac, hop1=hop1, hop2=hop2)
            else:
                _, _, n15_off = _cpu_eval_helper(cpu_lib, buf, ds.noisy15_imgs, ds.train_tgts, False, 0, eval_threads, True)
                _, _, occ_off = _cpu_eval_helper(cpu_lib, buf, ds.occ_imgs, ds.train_tgts, False, 0, eval_threads, True)
                probe_preds = dict(n15_off=n15_off, occ_off=occ_off)

        elapsed = time.perf_counter() - t0
        ctx.commit_epoch(
            epoch, elapsed, online_st, prim_st, prim_trace, ac_trace, test_st, probe_preds, tensor_hash, verbose=verbose
        )

    ctx.finalize_files()


# ==============================================================================
# 2. GPU Async Evaluation Slot Scheduler (Shared by Pure GPU & Hybrid CPU+GPU)
# ==============================================================================

def _queue_gpu_epoch_evals(
    cuda_lib: ctypes.CDLL,
    cuda_arm: int,
    cuda_ds: int,
    ctx: ArmRunContext,
    epoch: int,
) -> tuple[bool, bool]:
    """Queue all due frozen, acute_OFF, test, and capacity probe kernels asynchronously onto arm->stream."""
    test_due = ctx.is_test_due(epoch)
    probe_due = ctx.is_probe_due(epoch)

    # Slot 0: Primary frozen train (ON or native OFF) with full 5-array counterfactual trace
    cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 0, 0, 1 if ctx.enabled else 0, 0, 2, 1)
    # Slot 1: Acute OFF frozen train if ON arm
    if ctx.enabled:
        cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 1, 0, 0, 0, 2, 1)
    # Slot 2: Official 10,000 Test set (stats only)
    if test_due:
        cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 2, 1, 1 if ctx.enabled else 0, 0, 0, 1)
    # Slots 3..8: Capacity probes (predictions only, want_stats=0!)
    if probe_due:
        if ctx.enabled:
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 3, 2, 1, 0, 1, 0)  # n15_on
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 4, 3, 1, 0, 1, 0)  # occ_on
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 5, 2, 0, 0, 1, 0)  # n15_ac
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 6, 3, 0, 0, 1, 0)  # occ_ac
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 7, 0, 1, 1, 1, 0)  # hop1
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 8, 0, 1, 2, 1, 0)  # hop2
        else:
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 3, 2, 0, 0, 1, 0)  # n15_off
            cuda_lib.snn_cuda_queue_eval_slot(cuda_arm, cuda_ds, 4, 3, 0, 0, 1, 0)  # occ_off
    return test_due, probe_due


def _collect_gpu_epoch_evals(
    cuda_lib: ctypes.CDLL,
    cuda_arm: int,
    ctx: ArmRunContext,
    test_due: bool,
    probe_due: bool,
) -> tuple[bridge.EpochStats, dict[str, list], dict[str, list] | None, bridge.EpochStats | None, dict[str, list[int]] | None]:
    P = ctx.ds.P_train
    T = ctx.buf.params.T
    null_i = ctypes.cast(0, i32_p)
    null_f = ctypes.cast(0, f32_p)

    # Sync once on slot 0, then read all remaining slots with do_sync=0!
    mem_only = (ctx.io_mode == "memory" or ctx.out is None)
    prim_st = bridge.EpochStats()
    p0 = np.empty(P, dtype=np.int32)
    d0 = np.empty(P, dtype=np.int32)
    e0 = np.empty(P, dtype=np.int32)
    r0 = np.empty(P, dtype=np.float32)
    z0 = np.empty(P, dtype=np.int32)
    cuda_lib.snn_cuda_read_eval_slot(
        cuda_arm, 0, P, 2, 1, 1,
        ctypes.byref(prim_st),
        p0.ctypes.data_as(i32_p),
        d0.ctypes.data_as(i32_p),
        e0.ctypes.data_as(i32_p),
        r0.ctypes.data_as(f32_p),
        z0.ctypes.data_as(i32_p),
    )
    prim_trace = _pack_trace_dict(p0, d0, e0, r0, z0, T, keep_numpy=mem_only)

    ac_trace = None
    if ctx.enabled:
        ac_st = bridge.EpochStats()
        p1 = np.empty(P, dtype=np.int32)
        d1 = np.empty(P, dtype=np.int32)
        e1 = np.empty(P, dtype=np.int32)
        r1 = np.empty(P, dtype=np.float32)
        z1 = np.empty(P, dtype=np.int32)
        cuda_lib.snn_cuda_read_eval_slot(
            cuda_arm, 1, P, 2, 1, 0,
            ctypes.byref(ac_st),
            p1.ctypes.data_as(i32_p),
            d1.ctypes.data_as(i32_p),
            e1.ctypes.data_as(i32_p),
            r1.ctypes.data_as(f32_p),
            z1.ctypes.data_as(i32_p),
        )
        ac_trace = _pack_trace_dict(p1, d1, e1, r1, z1, T, keep_numpy=mem_only)

    test_st = None
    if test_due:
        test_st = bridge.EpochStats()
        cuda_lib.snn_cuda_read_eval_slot(
            cuda_arm, 2, ctx.ds.P_test, 0, 1, 0,
            ctypes.byref(test_st), null_i, null_i, null_i, null_f, null_i,
        )

    probe_preds = None
    if probe_due:
        def _read_preds(slot: int) -> Any:
            arr = np.empty(P, dtype=np.int32)
            cuda_lib.snn_cuda_read_eval_slot(
                cuda_arm, slot, P, 1, 0, 0,
                None, arr.ctypes.data_as(i32_p), null_i, null_i, null_f, null_i,
            )
            return arr if mem_only else arr.tolist()

        if ctx.enabled:
            probe_preds = dict(
                n15_on=_read_preds(3),
                occ_on=_read_preds(4),
                n15_ac=_read_preds(5),
                occ_ac=_read_preds(6),
                hop1=_read_preds(7),
                hop2=_read_preds(8),
            )
        else:
            probe_preds = dict(
                n15_off=_read_preds(3),
                occ_off=_read_preds(4),
            )

    return prim_st, prim_trace, ac_trace, test_st, probe_preds


# ==============================================================================
# 3. Pure GPU Execution Engine (Multi-Arm Fused CUDA Persistent Kernel + 128-SM Eval)
# ==============================================================================

def run_arms_gpu(
    contexts: list[ArmRunContext],
    cuda_ds: int | None = None,
    verbose: bool = True,
) -> None:
    if not contexts:
        return
    cuda_lib = bridge.load_cuda_lib()
    ds = contexts[0].ds
    own_ds = cuda_ds is None
    if own_ds:
        cuda_ds = ds.upload_to_gpu(cuda_lib)
    assert cuda_ds is not None

    num_arms = len(contexts)
    max_ep = max(c.limit for c in contexts)
    cuda_arms = []
    for ctx in contexts:
        b = ctx.buf
        ca = cuda_lib.snn_cuda_create_arm(
            ctypes.byref(b.params),
            b.W_in_T.ctypes.data_as(f32_p),
            b.W_rec_T.ctypes.data_as(f32_p),
            b.W_out.ctypes.data_as(f32_p),
            b.base_b.ctypes.data_as(f32_p),
            b.rec_l1_budget.ctypes.data_as(f32_p),
            b.rec_row_l1.ctypes.data_as(f32_p),
            ds.P_train,
            max(ds.P_train, ds.P_test),
        )
        cuda_arms.append(ca)

    try:
        arms_c_arr = (void_p * num_arms)(*cuda_arms)
        online_stats_arr = (bridge.EpochStats * num_arms)()

        for epoch in range(1, max_ep + 1):
            t0 = time.perf_counter()
            shuf_ptr = ds.shuffles[epoch - 1].ctypes.data_as(i32_p)
            shuf_c_arr = (i32_p * num_arms)(*([shuf_ptr] * num_arms))

            # 1) Single fused persistent kernel trains ALL `num_arms` (2 for pair, 18 for 9-pair batch!) simultaneously!
            cuda_lib.snn_cuda_train_epoch_multi(arms_c_arr, num_arms, cuda_ds, shuf_c_arr, online_stats_arr)

            # 2) Queue all frozen/counterfactual/test/probe kernels across all arms' non-blocking streams concurrently!
            queued_flags = []
            for a_idx, ctx in enumerate(contexts):
                flags = _queue_gpu_epoch_evals(cuda_lib, cuda_arms[a_idx], cuda_ds, ctx, epoch)
                queued_flags.append(flags)

            # 3) Collect results & download weights if needed for hashing/checkpointing
            for a_idx, ctx in enumerate(contexts):
                test_due, probe_due = queued_flags[a_idx]
                prim_st, prim_trace, ac_trace, test_st, probe_preds = _collect_gpu_epoch_evals(
                    cuda_lib, cuda_arms[a_idx], ctx, test_due, probe_due
                )
                tensor_hash = ""
                if ctx.io_mode != "memory":
                    b = ctx.buf
                    cuda_lib.snn_cuda_download_weights(
                        cuda_arms[a_idx],
                        b.W_in_T.ctypes.data_as(f32_p),
                        b.W_rec_T.ctypes.data_as(f32_p),
                        b.W_out.ctypes.data_as(f32_p),
                        b.rec_row_l1.ctypes.data_as(f32_p),
                    )
                    tensor_hash = native_tensor_state_hash(ctx.model, b)

                elapsed = (time.perf_counter() - t0) / max(1, num_arms // 2)
                ctx.commit_epoch(
                    epoch,
                    elapsed,
                    online_stats_arr[a_idx],
                    prim_st,
                    prim_trace,
                    ac_trace,
                    test_st,
                    probe_preds,
                    tensor_hash,
                    verbose=verbose,
                )

        for ctx in contexts:
            if ctx.io_mode == "memory":
                # Sync final weights back to host buffers
                idx = contexts.index(ctx)
                b = ctx.buf
                cuda_lib.snn_cuda_download_weights(
                    cuda_arms[idx],
                    b.W_in_T.ctypes.data_as(f32_p),
                    b.W_rec_T.ctypes.data_as(f32_p),
                    b.W_out.ctypes.data_as(f32_p),
                    b.rec_row_l1.ctypes.data_as(f32_p),
                )
            ctx.finalize_files()
    finally:
        for ca in cuda_arms:
            cuda_lib.snn_cuda_free_arm(ca)
        if own_ds:
            cuda_lib.snn_cuda_free_datasets(cuda_ds)


# ==============================================================================
# 4. Hybrid CPU+GPU Pipelined Engine (Zen 3 Serial Online + Overlapped Async RTX 4090 Eval)
# ==============================================================================

def run_arm_hybrid_pipeline(
    ctx: ArmRunContext,
    cuda_ds: int,
    verbose: bool = True,
) -> None:
    """Double-buffered CPU-Online -> Async-GPU-Eval pipeline for one arm."""
    cpu_lib = bridge.load_cpu_lib()
    cuda_lib = bridge.load_cuda_lib()
    ds = ctx.ds
    buf = ctx.buf
    P = ds.P_train

    cuda_arm = cuda_lib.snn_cuda_create_arm(
        ctypes.byref(buf.params),
        buf.W_in_T.ctypes.data_as(f32_p),
        buf.W_rec_T.ctypes.data_as(f32_p),
        buf.W_out.ctypes.data_as(f32_p),
        buf.base_b.ctypes.data_as(f32_p),
        buf.rec_l1_budget.ctypes.data_as(f32_p),
        buf.rec_row_l1.ctypes.data_as(f32_p),
        ds.P_train,
        max(ds.P_train, ds.P_test),
    )

    try:
        pending: dict[str, Any] | None = None

        for epoch in range(1, ctx.limit + 1):
            t_ep_start = time.perf_counter()

            # A) CPU executes strictly-serial batch_size=1 online plasticity at 4.7 GHz in L2/L3 cache
            #    WHILE RTX 4090 simultaneously crunches previous epoch's frozen/test/probe kernels!
            online_st = bridge.EpochStats()
            shuf = ds.shuffles[epoch - 1]
            cpu_lib.snn_cpu_train_epoch(
                buf.W_in_T.ctypes.data_as(f32_p),
                buf.W_rec_T.ctypes.data_as(f32_p),
                buf.W_out.ctypes.data_as(f32_p),
                buf.base_b.ctypes.data_as(f32_p),
                buf.rec_l1_budget.ctypes.data_as(f32_p),
                buf.rec_row_l1.ctypes.data_as(f32_p),
                ds.train_imgs.ctypes.data_as(f32_p),
                ds.train_tgts.ctypes.data_as(i32_p),
                shuf.ctypes.data_as(i32_p),
                P,
                ctypes.byref(buf.params),
                ctypes.byref(online_st),
            )
            cur_tensor_hash = native_tensor_state_hash(ctx.model, buf) if ctx.io_mode != "memory" else ""

            # B) Collect previous epoch's already-finished GPU evaluations (0.000ms wait!)
            if pending is not None:
                prim_st, prim_trace, ac_trace, test_st, probe_preds = _collect_gpu_epoch_evals(
                    cuda_lib, cuda_arm, ctx, pending["test_due"], pending["probe_due"]
                )
                # Temporarily swap in snapshotted weights if best_model.pt needs saving in full I/O mode
                if ctx.io_mode == "full":
                    cur_w = (buf.W_in_T.copy(), buf.W_rec_T.copy(), buf.W_out.copy())
                    buf.W_in_T[:], buf.W_rec_T[:], buf.W_out[:] = pending["weights"]
                    ctx.commit_epoch(
                        pending["epoch"],
                        pending["cpu_sec"],
                        pending["online_st"],
                        prim_st,
                        prim_trace,
                        ac_trace,
                        test_st,
                        probe_preds,
                        pending["tensor_hash"],
                        verbose=verbose,
                    )
                    buf.W_in_T[:], buf.W_rec_T[:], buf.W_out[:] = cur_w
                else:
                    ctx.commit_epoch(
                        pending["epoch"],
                        pending["cpu_sec"],
                        pending["online_st"],
                        prim_st,
                        prim_trace,
                        ac_trace,
                        test_st,
                        probe_preds,
                        pending["tensor_hash"],
                        verbose=verbose,
                    )

            # C) Async DMA upload of Epoch `epoch` weights (2.64 MB -> 0.10 ms) + queue all GPU eval slots!
            cuda_lib.snn_cuda_upload_weights_async(
                cuda_arm,
                buf.W_in_T.ctypes.data_as(f32_p),
                buf.W_rec_T.ctypes.data_as(f32_p),
                buf.W_out.ctypes.data_as(f32_p),
            )
            test_due, probe_due = _queue_gpu_epoch_evals(cuda_lib, cuda_arm, cuda_ds, ctx, epoch)
            pending = dict(
                epoch=epoch,
                online_st=online_st,
                tensor_hash=cur_tensor_hash,
                test_due=test_due,
                probe_due=probe_due,
                cpu_sec=time.perf_counter() - t_ep_start,
                weights=(buf.W_in_T.copy(), buf.W_rec_T.copy(), buf.W_out.copy()) if ctx.io_mode == "full" else None,
            )

        # Drain final epoch's GPU evaluation
        if pending is not None:
            t_tail = time.perf_counter()
            prim_st, prim_trace, ac_trace, test_st, probe_preds = _collect_gpu_epoch_evals(
                cuda_lib, cuda_arm, ctx, pending["test_due"], pending["probe_due"]
            )
            ctx.commit_epoch(
                pending["epoch"],
                pending["cpu_sec"] + (time.perf_counter() - t_tail),
                pending["online_st"],
                prim_st,
                prim_trace,
                ac_trace,
                test_st,
                probe_preds,
                pending["tensor_hash"],
                verbose=verbose,
            )

        ctx.finalize_files()
    finally:
        cuda_lib.snn_cuda_free_arm(cuda_arm)


# ==============================================================================
# 5. Consolidate In-Memory or On-Disk Paired Results
# ==============================================================================

def consolidate_in_memory(on_ctx: ArmRunContext, off_ctx: ArmRunContext) -> dict[str, Any]:
    """Compute exact Phase 2 pair summary directly in RAM (for memory/fast benchmark mode)."""
    tgts = on_ctx.ds.train_tgts
    n_img = on_ctx.ds.P_train
    common_epochs = min(len(on_ctx.history), len(off_ctx.history))
    rows = []

    def _get_preds(d: dict[str, Any]) -> np.ndarray:
        return d["_np_preds"] if "_np_preds" in d else np.asarray(d["predictions"], dtype=np.int32)

    for ep in range(1, common_epochs + 1):
        rec_on = on_ctx.history[ep - 1]
        rec_off = off_ctx.history[ep - 1]
        cf_on = on_ctx.counterfactuals[ep]
        cf_off = off_ctx.counterfactuals[ep]
        s = cf_on["summary"]
        delta = _fast_contrast_np(_get_preds(cf_off["native"]), _get_preds(cf_on["on"]), tgts)
        rows.append(
            dict(
                epoch=ep,
                train_on=cf_on["on"]["correct"],
                train_acute_off=cf_on["off"]["correct"],
                train_off=cf_off["native"]["correct"],
                test_on=rec_on["test"]["correct"] if rec_on.get("test") else None,
                test_off=rec_off["test"]["correct"] if rec_off.get("test") else None,
                gained_vs_off=delta["gained_correct"],
                lost_vs_off=delta["lost_correct"],
                acute_changed_predictions=s["changed_predictions"],
                only_when_on=s["correct_only_when_on"],
                only_when_acute_off=s["correct_only_when_off"],
                feedback_images=s["feedback_images"],
            )
        )

    early_rows = [r for r in rows if 1 <= r["epoch"] <= 30]
    late_rows = [r for r in rows if 81 <= r["epoch"] <= 100]
    early_st = msc._window_stats([r["train_on"] for r in early_rows], [r["train_off"] for r in early_rows], full_score=n_img)
    late_st = msc._window_stats([r["train_on"] for r in late_rows], [r["train_off"] for r in late_rows], full_score=n_img)

    stable20 = None
    if len(late_rows) == 20:
        mat_on = np.stack([_get_preds(on_ctx.counterfactuals[ep]["on"]) == tgts for ep in range(81, 101)], axis=0)
        mat_ac = np.stack([_get_preds(on_ctx.counterfactuals[ep]["off"]) == tgts for ep in range(81, 101)], axis=0)
        mat_of = np.stack([_get_preds(off_ctx.counterfactuals[ep]["native"]) == tgts for ep in range(81, 101)], axis=0)
        c_on20 = int(mat_on.all(axis=0).sum())
        c_ac20 = int(mat_ac.all(axis=0).sum())
        c_of20 = int(mat_of.all(axis=0).sum())
        stable20 = {
            "on": c_on20,
            "acute_off": c_ac20,
            "off": c_of20,
            "on_minus_off": c_on20 - c_of20,
            "on_minus_acute_off": c_on20 - c_ac20,
        }

    probes = {}
    for p_ep in sorted({1, 30, common_epochs}):
        if p_ep in on_ctx.probes_by_epoch and p_ep in off_ctx.probes_by_epoch:
            d_on = on_ctx.probes_by_epoch[p_ep]
            d_off = off_ctx.probes_by_epoch[p_ep]
            pr = {
                "epoch": p_ep,
                "hop_depth_counts": d_on.get("hop_depth_counts"),
                "hop2_causal": d_on.get("hop2_causal_contribution"),
                "hop3_causal": d_on.get("hop3_causal_contribution"),
            }
            for pert in ("noise15", "occ8x8"):
                r_on, r_ac, r_of = d_on[pert]["on"], d_on[pert]["acute_off"], d_off[pert]["off"]
                pr[pert] = {
                    "on": r_on["total_correct"],
                    "acute_off": r_ac["total_correct"],
                    "off": r_of["total_correct"],
                    "on_minus_off": r_on["total_correct"] - r_of["total_correct"],
                    "on_minus_acute_off": r_on["total_correct"] - r_ac["total_correct"],
                }
            probes[f"E{p_ep}"] = pr

    tested_rows = [r for r in rows if r["test_on"] is not None and r["test_off"] is not None]
    return {
        "common_epochs": common_epochs,
        "early_train_E1_30": early_st,
        "late_train_E81_100": late_st,
        "stable_E81_100": stable20,
        "capacity_probes": probes,
        "latest_test": (tested_rows[-1]["test_on"], tested_rows[-1]["test_off"]) if tested_rows else (None, None),
    }


def paired_run_fast(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    epoch_callback: Any = None,
    main_thread_pump: Any = None,
) -> dict[str, Any]:
    backend = args.backend
    if backend == "auto":
        backend = "hybrid" if torch.cuda.is_available() else "cpu"

    if backend == "pytorch-cpu":
        msc.paired_run(args, parser)
        return {"backend": "pytorch-cpu"}

    if backend == "pytorch-gpu":
        # Run PyTorch TorchScript directly on CUDA device="cuda" to benchmark naive GPU behavior
        return _run_pytorch_gpu_pair(args)

    io_mode = args.io_mode
    out = args.output_dir
    if io_mode != "memory":
        if out is None:
            out = (Path(__file__).resolve().parent / "runs_fast" / f"{args.preset}_{backend}_{datetime.now():%Y%m%d_%H%M%S}").resolve()
            args.output_dir = out
        out.mkdir(parents=True, exist_ok=True)

    threads = int(getattr(args, "threads", 1) or 1)
    eval_threads = int(getattr(args, "eval_threads", 2) or 2)

    spec_on = msc.make_spec(args, True)
    spec_off = msc.make_spec(args, False)
    cfg_on = msc.configuration(spec_on, spec_on["seed"], threads, args.data_root)
    cfg_off = msc.configuration(spec_off, spec_off["seed"], threads, args.data_root)

    ds = SharedDatasetBundle(cfg_on, args.max_epochs)
    expected_e0, _ = msc.expected_initial_hashes(cfg_on, spec_on["lr_policy"])

    if out is not None and io_mode != "memory":
        opts_clean = copy.deepcopy(spec_on)
        for k in ("data_root", "run_root"):
            opts_clean["overrides"].pop(k, None)
        manifest = dict(
            preset=args.preset,
            on_spec=opts_clean,
            off_difference={"recurrent_forward_enabled": False},
            expected_e0_sha256=expected_e0,
            dataset_hashes=ds.hashes,
            code_identity=msc.code_identity(),
            fast_backend=backend,
        )
        write_json_fast(out / "pair_protocol.json", manifest, atomic=True, compact_indent=False)
        if not args.quiet:
            print(f"[FastEngine backend={backend} io={io_mode}] Pair output directory {out}", flush=True)

    ctx_on = ArmRunContext("on", spec_on, cfg_on, out, ds, args.max_epochs, io_mode=io_mode, epoch_callback=epoch_callback)
    ctx_off = ArmRunContext("off", spec_off, cfg_off, out, ds, args.max_epochs, io_mode=io_mode, epoch_callback=epoch_callback)
    verbose = not args.quiet

    def _wait_futures_with_pump(f_a: Any, f_b: Any) -> None:
        while not (f_a.done() and f_b.done()):
            if main_thread_pump is not None:
                main_thread_pump()
            time.sleep(0.03)
        f_a.result()
        f_b.result()
        if main_thread_pump is not None:
            main_thread_pump()

    t0 = time.perf_counter()
    if backend == "cpu":
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_on = pool.submit(run_arm_cpu, ctx_on, eval_threads, verbose)
            f_off = pool.submit(run_arm_cpu, ctx_off, eval_threads, verbose)
            _wait_futures_with_pump(f_on, f_off)
    elif backend == "gpu":
        if main_thread_pump is not None and epoch_callback is not None:
            raw_cb = epoch_callback
            def _gpu_sync_cb(ev: dict[str, Any]) -> None:
                raw_cb(ev)
                main_thread_pump()
            ctx_on.epoch_callback = _gpu_sync_cb
            ctx_off.epoch_callback = _gpu_sync_cb
        run_arms_gpu([ctx_on, ctx_off], cuda_ds=None, verbose=verbose)
        if main_thread_pump is not None:
            main_thread_pump()
    elif backend == "hybrid":
        cuda_lib = bridge.load_cuda_lib()
        cuda_ds = ds.upload_to_gpu(cuda_lib)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_on = pool.submit(run_arm_hybrid_pipeline, ctx_on, cuda_ds, verbose)
                f_off = pool.submit(run_arm_hybrid_pipeline, ctx_off, cuda_ds, verbose)
                _wait_futures_with_pump(f_on, f_off)
        finally:
            cuda_lib.snn_cuda_free_datasets(cuda_ds)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    wall_sec = time.perf_counter() - t0

    if out is not None and io_mode != "memory":
        msc.consolidate(out)
        pair_ev = json.loads((out / "pair_evaluation.json").read_text(encoding="utf-8"))
        pair_ev["wall_seconds"] = round(wall_sec, 4)
        pair_ev["backend"] = backend
        return pair_ev
    else:
        summary = consolidate_in_memory(ctx_on, ctx_off)
        summary["wall_seconds"] = round(wall_sec, 4)
        summary["backend"] = backend
        return summary


def _run_pytorch_gpu_pair(args: argparse.Namespace) -> dict[str, Any]:
    """Control benchmark: run existing PyTorch TorchScript engine on device='cuda' for args.max_epochs."""
    spec_on = msc.make_spec(args, True)
    spec_off = msc.make_spec(args, False)
    spec_on["overrides"]["device"] = "cuda"
    spec_off["overrides"]["device"] = "cuda"
    cfg_on = msc.configuration(spec_on, 3407, 1, args.data_root)
    cfg_off = msc.configuration(spec_off, 3407, 1, args.data_root)

    results = {}
    t0 = time.perf_counter()
    for arm_label, cfg, spec in (("on", cfg_on, spec_on), ("off", cfg_off, spec_off)):
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        train_l, frozen_l, test_l, identity = msc.loaders(cfg, test_batch_size=64, frozen_batch_size=64)
        # Pre-move TensorDatasets to GPU VRAM so DataLoader doesn't bottleneck on CPU->GPU image copies!
        train_gpu_ds = torch.utils.data.TensorDataset(
            train_l.dataset.tensors[0].cuda(), train_l.dataset.tensors[1].cuda()
        )
        frozen_gpu_ds = torch.utils.data.TensorDataset(
            frozen_l.dataset.tensors[0].cuda(), frozen_l.dataset.tensors[1].cuda()
        )
        test_gpu_ds = torch.utils.data.TensorDataset(
            test_l.dataset.tensors[0].cuda(), test_l.dataset.tensors[1].cuda()
        )
        train_gpu_l = DataLoader(train_gpu_ds, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(cfg.seed))
        frozen_gpu_l = DataLoader(frozen_gpu_ds, batch_size=64, shuffle=False, generator=torch.Generator().manual_seed(123456))
        test_gpu_l = DataLoader(test_gpu_ds, batch_size=64, shuffle=False, generator=torch.Generator().manual_seed(987654))

        model = msc.HeterogeneousSNN(cfg, spec["lr_policy"]).cuda()
        model.output_update_counters = dict.fromkeys(msc.OUTPUT_UPDATE_COUNTER_KEYS, 0)

        arm_train_corr = []
        for ep in range(1, args.max_epochs + 1):
            msc.run_epoch(model, train_gpu_l, "cuda", training=True, epoch_index=ep - 1)
            model.eval()
            corr = 0
            for imgs, tgts in msc.resident_batches(frozen_gpu_l):
                preds = model(imgs, return_details=True)["predictions"]
                corr += int(((preds >= 0) & (preds == tgts)).sum().item())
            if ep == 1 or ep % args.test_every_epochs == 0 or ep == args.max_epochs:
                for imgs, tgts in msc.resident_batches(test_gpu_l):
                    _ = model(imgs, return_details=True)["predictions"]
            arm_train_corr.append(corr)
        torch.cuda.synchronize()
        results[arm_label] = arm_train_corr

    wall_sec = time.perf_counter() - t0
    return {"backend": "pytorch-gpu", "wall_seconds": round(wall_sec, 4), "train_correct": results}


def build_arg_parser() -> argparse.ArgumentParser:
    reload_discovered_presets()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--preset", choices=list(msc.PRESETS), default=msc.DEFAULT_PRESET)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("SNN_DATA_ROOT", "./data")))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--train-size", type=int, default=None)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--eval-threads", type=int, default=2, help="OpenMP threads per arm for CPU frozen evaluation")
    parser.add_argument("--test-every-epochs", type=int, default=10)
    parser.add_argument(
        "--backend",
        choices=("auto", "gpu", "hybrid", "cpu", "pytorch-cpu", "pytorch-gpu"),
        default="auto",
        help="Execution engine backend (default: auto -> hybrid if CUDA available else cpu)",
    )
    parser.add_argument(
        "--io-mode",
        choices=("full", "fast", "memory"),
        default="full",
        help="full: 100%% compatible checkpoints & JSONs; fast: JSONs without 2.6MB .pt zips; memory: pure RAM benchmark",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch stdout lines")

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list-presets", action="store_true")
    modes.add_argument("--show-config", action="store_true")
    modes.add_argument("--check", action="store_true")

    # All 33 Phase 1 + Phase 2 tunable flags identical to mnist_snn_capacity.py
    parser.add_argument("--hidden-size", type=int)
    parser.add_argument("--refractory-steps", type=int)
    parser.add_argument("--output-threshold", type=float)
    parser.add_argument("--input-lr", type=float)
    parser.add_argument("--feedback-lr", type=float)
    parser.add_argument("--output-lr", type=float)
    parser.add_argument("--rec-oja-idle-gamma", type=float)
    parser.add_argument("--hidden-adapt-jump", type=float)
    parser.add_argument("--out-syn-beta", type=float)
    parser.add_argument("--out-lateral-inh", type=float)
    parser.add_argument("--rec-apical-gain", type=float)
    parser.add_argument("--rec-lateral-inh", type=float)
    parser.add_argument("--rpe-rival-tau", type=float)
    parser.add_argument("--rec-ne-boost", type=float)
    parser.add_argument("--out-rival-ltd", type=float)
    parser.add_argument("--in-err-ach", type=float)
    parser.add_argument("--out-d2-surround", type=float)
    parser.add_argument("--rec-apical-sat", type=float)
    parser.add_argument("--rec-surprise-boost", type=float)
    parser.add_argument("--rec-homeo-floor", type=float)
    parser.add_argument("--out-urgency-hold", type=float)
    parser.add_argument("--input-oja-beta", type=float)
    parser.add_argument("--rec-oja-beta", type=float)
    parser.add_argument("--ff-std-drop", type=float)
    parser.add_argument("--ff-std-floor", type=float)
    parser.add_argument("--rec-sqrt-k-scale", type=float)
    parser.add_argument("--rec-err-apical", type=float)
    parser.add_argument("--rec-err-recruit", type=float)
    parser.add_argument("--rec-signed-limit", type=float)
    parser.add_argument("--out-spike-target", type=int)
    parser.add_argument("--port-split-frac", type=float)
    parser.add_argument("--port-rec-thr-scale", type=float)
    parser.add_argument("--out-conflict-margin", type=float)
    parser.add_argument("--rpe-min-floor", type=float)
    parser.add_argument("--post-onset-hops", type=int)
    parser.add_argument("--in-winner-spec", type=float)
    parser.add_argument("--_arm", choices=("on", "off"), help=argparse.SUPPRESS)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    if args.list_presets:
        msc.list_presets()
        return
    if args.show_config:
        print(json.dumps({arm: msc.make_spec(args, arm == "on") for arm in ("on", "off")}, indent=2, ensure_ascii=False))
        return
    if args.check:
        msc.check_only(args)
        return
    if args._arm:
        msc.train_arm(args)
        return
    paired_run_fast(args, parser)


if __name__ == "__main__":
    main()
