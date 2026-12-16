#include "snn_common.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SNN_MAX_EVAL_SLOTS 10
#define SNN_MAX_MULTI_ARMS 64

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, __LINE__,                      \
                    cudaGetErrorString(err__));                                                   \
            abort();                                                                              \
        }                                                                                         \
    } while (0)

struct SNNCudaDataset {
    int32_t D;
    int32_t P_train;
    int32_t P_test;
    float* d_train_imgs;
    int32_t* d_train_tgts;
    float* d_test_imgs;
    int32_t* d_test_tgts;
    float* d_noisy15_imgs;
    float* d_occ_imgs;
};

struct PerSampleEvalOut {
    int32_t prediction;
    int32_t decision_step;
    int32_t effective_steps;
    int32_t nonzero_rec_steps;
    int32_t ties;
    int32_t exact_ties;
    int32_t hid_pos_cnt;
    int32_t pad0;
    float mean_abs_rec_current;
    float rec_pre_rate;
    float input_rate;
    float output_rate;
    float hidden_mean;
    float raw_mean;
    float loss;
    float confidence;
    float entropy;
    float out_rates[SNN_MAX_C];
};

struct SNNCudaArm {
    SNNParams params;
    int32_t max_eval_samples;
    cudaStream_t stream;

    // Device model buffers
    float* d_W_in_T;
    float* d_W_rec_T;
    float* d_W_out;
    float* d_base_b;
    float* d_rec_l1_budget;
    float* d_rec_row_l1;

    // Device per-epoch & multi-slot eval buffers
    int32_t* d_shuffle;
    EpochStats* d_online_stats;
    PerSampleEvalOut* d_eval_samples;
    uint32_t* d_eval_winners;

    EpochStats* d_slot_stats[SNN_MAX_EVAL_SLOTS];
    int32_t* d_slot_preds[SNN_MAX_EVAL_SLOTS];
    int32_t* d_slot_dec_steps[SNN_MAX_EVAL_SLOTS];
    int32_t* d_slot_eff_steps[SNN_MAX_EVAL_SLOTS];
    float* d_slot_rec_cur[SNN_MAX_EVAL_SLOTS];
    int32_t* d_slot_nz_rec[SNN_MAX_EVAL_SLOTS];

    // Pinned host staging buffers for zero-stall async DMA (Hybrid CPU+GPU overlap)
    float* h_pin_W_in_T;
    float* h_pin_W_rec_T;
    float* h_pin_W_out;
    int32_t* h_pin_shuffle;
    EpochStats* h_pin_online_stats;

    EpochStats* h_pin_slot_stats[SNN_MAX_EVAL_SLOTS];
    int32_t* h_pin_slot_preds[SNN_MAX_EVAL_SLOTS];
    int32_t* h_pin_slot_dec_steps[SNN_MAX_EVAL_SLOTS];
    int32_t* h_pin_slot_eff_steps[SNN_MAX_EVAL_SLOTS];
    float* h_pin_slot_rec_cur[SNN_MAX_EVAL_SLOTS];
    int32_t* h_pin_slot_nz_rec[SNN_MAX_EVAL_SLOTS];
};

namespace {

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* s_warp) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    float total = s_warp[0];
    __syncthreads();
    return total;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_max(float val, float* s_warp) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? s_warp[lane] : -1e30f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        }
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

template <int NUM_WARPS>
__device__ __forceinline__ int deterministic_compact_idx(
    bool pred,
    int tid,
    int* s_warp_cnt,
    int16_t* out_indices
) {
    int lane = tid & 31;
    int warp = tid >> 5;
    uint32_t mask = __ballot_sync(0xffffffff, pred);
    if (lane == 0) s_warp_cnt[warp] = __popc(mask);
    __syncthreads();
    if (warp == 0 && lane == 0) {
        int acc = 0;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            int c = s_warp_cnt[w];
            s_warp_cnt[w] = acc;
            acc += c;
        }
        s_warp_cnt[NUM_WARPS] = acc;
    }
    __syncthreads();
    if (pred) {
        int pos = s_warp_cnt[warp] + __popc(mask & ((1u << lane) - 1u));
        out_indices[pos] = (int16_t)tid;
    }
    int total = s_warp_cnt[NUM_WARPS];
    __syncthreads();
    return total;
}

// Disjoint forward/update union keeps <512> shared memory < 32 KB -> 3 blocks (1536 threads = 100% occupancy) per SM!
template <int BLOCK_THREADS>
struct SharedSampleMem {
    static constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    float s_warp[32];
    int s_warp_cnt[33];

    float s_input_sum[SNN_MAX_D];
    uint64_t s_pre_act_mask[BLOCK_THREADS];
    float s_elig_score[BLOCK_THREADS];
    int16_t s_elig_idx[BLOCK_THREADS];
    float s_vec[BLOCK_THREADS];
    float s_vec2[BLOCK_THREADS];

    union {
        struct {
            float s_drive[SNN_MAX_D];
            float s_phase[SNN_MAX_D];
            float s_vesicle[SNN_MAX_D];
            float s_nz_in_val[SNN_MAX_D];
            int16_t s_nz_in_idx[SNN_MAX_D];
            int16_t s_prev_spikes[BLOCK_THREADS];
            int16_t s_cur_spikes[BLOCK_THREADS];
        } fwd;
        struct {
            int16_t s_rows[BLOCK_THREADS];
            uint64_t s_post_mask[BLOCK_THREADS];
            float s_gain[BLOCK_THREADS];
            float s_gain0[BLOCK_THREADS];
            float s_decay[BLOCK_THREADS];
            float s_partial_l1[NUM_WARPS][64];
        } upd;
    } phase_mem;

    float s_out_mem[SNN_MAX_C];
    float s_out_syn[SNN_MAX_C];
    float s_out_cnt[SNN_MAX_C];
    int32_t s_first_steps[SNN_MAX_C];
    float s_dec_voltages[SNN_MAX_C];
    float s_modulation[SNN_MAX_C];
    int16_t s_act_cls[SNN_MAX_C];

    int32_t s_prediction;
    int32_t s_decision_step;
    int32_t s_effective_steps;
    int32_t s_simulated_steps;
    int32_t s_nonzero_rec_steps;
    int32_t s_ties;
    int32_t s_exact_ties;
    int32_t s_stop_flag;
    int32_t s_n_act_cls;
    int32_t s_target_corr;
    float s_rec_abs_sum;
    float s_rival_gap;
    int32_t s_rival_idx;
    float s_rival_v;
    float s_urgency_decay;
    float s_conflict_decay;
    int32_t s_rec_hops_used;
    int32_t s_pre_seen;
    int32_t s_onset_t;
};

template <int BLOCK_THREADS>
struct NeuronRegs {
    float membrane;
    float last_rec_v;
    float last_step_v;
    int32_t can_fire_at;
    float adapt_thresh;
    float pre_trace;
    float elig_at_dec;
    float eligibility;
    float hidden_count;
    float candidate_count;
    float rec_pre_sum;
    uint64_t post_step_mask;
};

template <int BLOCK_THREADS>
__device__ void device_forward_sample(
    const float* __restrict__ img,
    const float* __restrict__ W_in_T,
    const float* __restrict__ W_rec_T,
    const float* __restrict__ W_out,
    const SNNParams& p,
    bool training,
    SharedSampleMem<BLOCK_THREADS>& sm,
    NeuronRegs<BLOCK_THREADS>& nr
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int D = p.D;
    const int H = p.H;
    const int H_pad = p.H_pad;
    const int C = p.C;
    const int T = p.T;
    const int k = p.k;
    const int enc = training ? p.encoding_mode : p.eval_encoding_mode;
    auto& fw = sm.phase_mem.fwd;

    for (int i = tid; i < D; i += BLOCK_THREADS) {
        float v = img[i] * p.input_scale;
        if (enc != 1) {
            v = fminf(fmaxf(v, 0.0f), 1.0f);
        }
        fw.s_drive[i] = v;
        fw.s_phase[i] = 0.0f;
        sm.s_input_sum[i] = 0.0f;
        if (p.ff_std_drop > 0.0f) fw.s_vesicle[i] = 1.0f;
    }

    nr.membrane = 0.0f;
    nr.last_rec_v = 0.0f;
    nr.last_step_v = 0.0f;
    nr.can_fire_at = 0;
    nr.adapt_thresh = 0.0f;
    nr.pre_trace = 0.0f;
    nr.elig_at_dec = 0.0f;
    nr.eligibility = 0.0f;
    nr.hidden_count = 0.0f;
    nr.candidate_count = 0.0f;
    nr.rec_pre_sum = 0.0f;
    nr.post_step_mask = 0ULL;

    if (tid < C) {
        sm.s_out_mem[tid] = 0.0f;
        sm.s_out_syn[tid] = 0.0f;
        sm.s_out_cnt[tid] = 0.0f;
        sm.s_first_steps[tid] = T;
        sm.s_dec_voltages[tid] = 0.0f;
    }
    if (tid == 0) {
        sm.s_prediction = -1;
        sm.s_decision_step = T;
        sm.s_effective_steps = 0;
        sm.s_simulated_steps = 0;
        sm.s_nonzero_rec_steps = 0;
        sm.s_ties = 0;
        sm.s_exact_ties = 0;
        sm.s_stop_flag = 0;
        sm.s_rec_abs_sum = 0.0f;
        sm.s_rival_gap = 0.0f;
        sm.s_rival_idx = 0;
        sm.s_rival_v = 0.0f;
        sm.s_urgency_decay = 1.0f;
        sm.s_conflict_decay = 1.0f;
        sm.s_rec_hops_used = 0;
        sm.s_pre_seen = 0;
        sm.s_onset_t = -1;
    }
    if (training && tid < H) {
        sm.s_pre_act_mask[tid] = 0ULL;
    }
    __syncthreads();

    const float inv_hidden_div = 1.0f / p.hidden_divisor;
    const float inv_rec_div = 1.0f / p.recurrent_divisor;
    const float inv_out_div = 1.0f / p.output_divisor;
    const int in_only_start = p.use_port ? (H - 2 * p.n_spec) : H;
    const int out_only_start = p.use_port ? (H - p.n_spec) : H;
    const bool btsp_track = (p.post_onset_hops > 0) && (p.rec_err_apical > 0.0f);
    const bool track_rival = (p.rpe_rival_tau > 0.0f) || (p.out_rival_ltd > 0.0f) ||
                             (p.out_d2_surround > 0.0f) || (p.rec_surprise_boost > 0.0f) || btsp_track;
    const bool track_rival1 = (p.out_rival_ltd > 0.0f) || (p.out_d2_surround > 0.0f) || btsp_track;

    int prev_spike_cnt = 0;

    for (int t = 0; t < T; ++t) {
        if (tid == 0) sm.s_effective_steps += 1;

        bool fired0 = false;
        float drv_sp0 = 0.0f;
        if (tid < D) {
            float drv = fw.s_drive[tid];
            if (enc == 0) {
                if (drv > 0.0f) {
                    float adv = fw.s_phase[tid] + drv;
                    if (adv >= 1.0f) {
                        fw.s_phase[tid] = adv - 1.0f;
                        fired0 = true;
                        drv_sp0 = 1.0f;
                        if (p.ff_std_drop > 0.0f) {
                            float fv = fw.s_vesicle[tid];
                            drv_sp0 = fv;
                            fw.s_vesicle[tid] = fv - p.ff_std_drop * (fv - p.ff_std_floor);
                        }
                        sm.s_input_sum[tid] += drv_sp0;
                    } else {
                        fw.s_phase[tid] = adv;
                    }
                }
            } else if (drv > 0.0f) {
                fired0 = true;
                drv_sp0 = drv;
                if (p.ff_std_drop > 0.0f) {
                    float fv = fw.s_vesicle[tid];
                    drv_sp0 = drv * fv;
                    fw.s_vesicle[tid] = fv - p.ff_std_drop * (fv - p.ff_std_floor) * drv;
                }
                sm.s_input_sum[tid] += drv_sp0;
            }
        }
        int n_in = deterministic_compact_idx<NUM_WARPS>(fired0, tid, sm.s_warp_cnt, fw.s_nz_in_idx);

        if (BLOCK_THREADS < SNN_MAX_D) {
            int i2 = tid + BLOCK_THREADS;
            bool fired1 = false;
            float drv_sp1 = 0.0f;
            if (i2 < D) {
                float drv = fw.s_drive[i2];
                if (enc == 0) {
                    if (drv > 0.0f) {
                        float adv = fw.s_phase[i2] + drv;
                        if (adv >= 1.0f) {
                            fw.s_phase[i2] = adv - 1.0f;
                            fired1 = true;
                            drv_sp1 = 1.0f;
                            if (p.ff_std_drop > 0.0f) {
                                float fv = fw.s_vesicle[i2];
                                drv_sp1 = fv;
                                fw.s_vesicle[i2] = fv - p.ff_std_drop * (fv - p.ff_std_floor);
                            }
                            sm.s_input_sum[i2] += drv_sp1;
                        } else {
                            fw.s_phase[i2] = adv;
                        }
                    }
                } else if (drv > 0.0f) {
                    fired1 = true;
                    drv_sp1 = drv;
                    if (p.ff_std_drop > 0.0f) {
                        float fv = fw.s_vesicle[i2];
                        drv_sp1 = drv * fv;
                        fw.s_vesicle[i2] = fv - p.ff_std_drop * (fv - p.ff_std_floor) * drv;
                    }
                    sm.s_input_sum[i2] += drv_sp1;
                }
            }
            int lane = tid & 31;
            int warp = tid >> 5;
            uint32_t mask = __ballot_sync(0xffffffff, fired1);
            if (lane == 0) sm.s_warp_cnt[warp] = __popc(mask);
            __syncthreads();
            if (warp == 0 && lane == 0) {
                int acc = n_in;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    int c = sm.s_warp_cnt[w];
                    sm.s_warp_cnt[w] = acc;
                    acc += c;
                }
                sm.s_warp_cnt[NUM_WARPS] = acc;
            }
            __syncthreads();
            if (fired1) {
                int pos = sm.s_warp_cnt[warp] + __popc(mask & ((1u << lane) - 1u));
                fw.s_nz_in_idx[pos] = (int16_t)i2;
                fw.s_nz_in_val[pos] = drv_sp1;
            }
            n_in = sm.s_warp_cnt[NUM_WARPS];
            __syncthreads();
        }
        const bool unit_ff = (enc == 0 && p.ff_std_drop <= 0.0f);
        if (!unit_ff) {
            sm.s_vec[tid] = drv_sp0;
            __syncthreads();
            for (int s = tid; s < n_in; s += BLOCK_THREADS) {
                int pix = fw.s_nz_in_idx[s];
                if (pix < BLOCK_THREADS) fw.s_nz_in_val[s] = sm.s_vec[pix];
            }
            __syncthreads();
        }

        if (prev_spike_cnt > 0 && tid < prev_spike_cnt) {
            int pre_h = fw.s_prev_spikes[tid];
            if (training) sm.s_pre_act_mask[pre_h] |= (1ULL << t);
        }
        if (tid < H && prev_spike_cnt > 0) {
            for (int s = 0; s < prev_spike_cnt; ++s) {
                if (fw.s_prev_spikes[s] == tid) {
                    nr.rec_pre_sum += 1.0f;
                    break;
                }
            }
        }

        bool compute_rec = (p.recurrent_forward_enabled != 0) && (prev_spike_cnt > 0);
        if (p.max_recurrent_hops > 0 && sm.s_rec_hops_used >= p.max_recurrent_hops) {
            compute_rec = false;
        }

        float rec_cur = 0.0f;
        if (compute_rec) {
            if (tid < H) {
                float acc = 0.0f;
                for (int s = 0; s < prev_spike_cnt; ++s) {
                    acc += W_rec_T[(size_t)fw.s_prev_spikes[s] * H_pad + tid];
                }
                rec_cur = acc * inv_rec_div;
            }
            if (p.rec_lateral_inh > 0.0f) {
                if (p.use_port && p.post_onset_hops > 0) {
                    float pv1 = (tid < out_only_start && rec_cur > 0.0f) ? rec_cur : 0.0f;
                    float ps1 = block_reduce_sum<NUM_WARPS>(pv1, sm.s_warp);
                    float pv2 = (tid >= out_only_start && tid < H && rec_cur > 0.0f) ? rec_cur : 0.0f;
                    float ps2 = block_reduce_sum<NUM_WARPS>(pv2, sm.s_warp);
                    if (tid < out_only_start) {
                        rec_cur -= p.rec_lateral_inh * (ps1 / (float)max(1, out_only_start));
                    } else if (tid < H) {
                        rec_cur -= p.rec_lateral_inh * (ps2 / (float)max(1, H - out_only_start));
                    }
                } else {
                    float pos_val = (tid < H && rec_cur > 0.0f) ? rec_cur : 0.0f;
                    float pos_sum = block_reduce_sum<NUM_WARPS>(pos_val, sm.s_warp);
                    if (tid < H) {
                        rec_cur -= p.rec_lateral_inh * (pos_sum / (float)H);
                    }
                }
            }
        }

        float ff_cur = 0.0f;
        if (tid < H) {
            float acc = 0.0f;
            if (unit_ff) {
                #pragma unroll 4
                for (int s = 0; s < n_in; ++s) {
                    acc += W_in_T[(size_t)fw.s_nz_in_idx[s] * H_pad + tid];
                }
            } else {
                for (int s = 0; s < n_in; ++s) {
                    acc += fw.s_nz_in_val[s] * W_in_T[(size_t)fw.s_nz_in_idx[s] * H_pad + tid];
                }
            }
            ff_cur = acc * inv_hidden_div;
        }

        if (compute_rec) {
            if (p.rec_apical_gain > 0.0f && tid < H) {
                if (p.use_port && tid >= out_only_start) {
                    rec_cur *= (1.0f + 0.5f * p.rec_apical_gain);
                } else {
                    float basal = fmaxf(nr.membrane * p.hidden_decay + ff_cur, 0.0f);
                    if (p.rec_apical_sat > 0.0f) {
                        basal = tanhf(basal / p.rec_apical_sat) * p.rec_apical_sat;
                    }
                    rec_cur *= (1.0f + p.rec_apical_gain * basal);
                }
            }
            float my_abs = (tid < H) ? fabsf(rec_cur) : 0.0f;
            float cur_l1 = block_reduce_sum<NUM_WARPS>(my_abs, sm.s_warp);
            if (tid == 0) {
                sm.s_rec_abs_sum += cur_l1;
                if (cur_l1 > 0.0f) {
                    if (p.max_recurrent_hops > 0) sm.s_rec_hops_used += 1;
                    if (!training) sm.s_nonzero_rec_steps += 1;
                }
            }
            __syncthreads();
        }

        float v = 0.0f;
        float eff_thr = p.hidden_threshold;
        bool elig = false;
        float my_score = -1e30f;

        if (tid < H) {
            float ff_h = (p.use_port && p.post_onset_hops > 0 && tid >= out_only_start) ? 0.0f : ff_cur;
            v = nr.membrane * p.hidden_decay + ff_h + (compute_rec ? rec_cur : 0.0f);
            if (p.hidden_refractory_steps > 0 && nr.can_fire_at > t) {
                v = 0.0f;
            }
            nr.last_step_v = v;
            if (compute_rec && p.post_onset_hops > 0) {
                nr.last_rec_v = v;
            }
            float base_thr = (p.use_port && tid >= out_only_start)
                                 ? (p.hidden_threshold * p.port_rec_thr_scale)
                                 : p.hidden_threshold;
            eff_thr = base_thr + (p.hidden_adapt_jump > 0.0f ? nr.adapt_thresh : 0.0f);
            elig = (v >= eff_thr);
            if (elig) {
                nr.candidate_count += 1.0f;
                my_score = p.use_port ? (v - eff_thr)
                                      : (p.hidden_adapt_jump > 0.0f ? (v - nr.adapt_thresh) : v);
            }
        }

        int n_elig = deterministic_compact_idx<NUM_WARPS>(elig, tid, sm.s_warp_cnt, sm.s_elig_idx);
        bool emit = false;
        if (n_elig > 0) {
            if (p.use_port && p.post_onset_hops > 0) {
                sm.s_vec[tid] = my_score;
                __syncthreads();
                for (int e = tid; e < n_elig; e += BLOCK_THREADS) {
                    sm.s_elig_score[e] = sm.s_vec[sm.s_elig_idx[e]];
                }
                __syncthreads();
                if (elig) {
                    int g_lo = 0, g_hi = in_only_start;
                    int quota = max(2, min(in_only_start, (int)floorf((float)in_only_start * 0.22f + 0.5f)));
                    if (tid >= out_only_start) {
                        g_lo = out_only_start;
                        g_hi = H;
                        quota = min(p.n_spec, k);
                    } else if (tid >= in_only_start) {
                        g_lo = in_only_start;
                        g_hi = out_only_start;
                        quota = min(p.n_spec, max(1, (k * 7 + 4) / 8));
                    }
                    int higher = 0;
                    for (int j = 0; j < n_elig; ++j) {
                        int ij = sm.s_elig_idx[j];
                        if (ij >= g_lo && ij < g_hi) {
                            float sj = sm.s_elig_score[j];
                            higher += (sj > my_score) || (sj == my_score && ij < tid);
                        }
                    }
                    emit = (higher < quota);
                }
                __syncthreads();
            } else if (n_elig <= k || k >= H) {
                emit = elig;
            } else {
                sm.s_vec[tid] = my_score;
                __syncthreads();
                for (int e = tid; e < n_elig; e += BLOCK_THREADS) {
                    sm.s_elig_score[e] = sm.s_vec[sm.s_elig_idx[e]];
                }
                __syncthreads();
                if (elig) {
                    int higher = 0;
                    for (int j = 0; j < n_elig; ++j) {
                        float sj = sm.s_elig_score[j];
                        int ij = sm.s_elig_idx[j];
                        higher += (sj > my_score) || (sj == my_score && ij < tid);
                    }
                    emit = (higher < k);
                }
                __syncthreads();
            }
        }

        int cur_spike_cnt = deterministic_compact_idx<NUM_WARPS>(emit, tid, sm.s_warp_cnt, fw.s_cur_spikes);
        const bool burst_sub_reset = (p.post_onset_hops > 0) && (cur_spike_cnt > 0);

        if (tid < H) {
            if (emit) {
                nr.hidden_count += 1.0f;
                nr.post_step_mask |= (1ULL << t);
                if (p.hidden_refractory_steps > 0) {
                    nr.can_fire_at = t + p.hidden_refractory_steps + 1;
                }
            }
            float next_v = burst_sub_reset ? 0.0f : (emit ? (v - eff_thr) : ((p.reset_suppressed && elig) ? 0.0f : v));
            nr.membrane = next_v;
            if (p.hidden_adapt_jump > 0.0f) {
                nr.adapt_thresh = nr.adapt_thresh * p.hidden_adapt_decay + (emit ? p.hidden_adapt_jump : 0.0f);
            }
            nr.pre_trace = nr.pre_trace * p.pre_decay + (emit ? 1.0f : 0.0f);
        }

        if (tid < C) {
            const float* w_row = W_out + (size_t)tid * H_pad;
            float sum = 0.0f;
            for (int s = 0; s < cur_spike_cnt; ++s) {
                sum += w_row[fw.s_cur_spikes[s]];
            }
            sm.s_vec[tid] = sum * inv_out_div;
        }
        __syncthreads();

        if (tid == 0) {
            if (cur_spike_cnt > 0 && sm.s_onset_t < 0) sm.s_onset_t = t;
            if (p.out_urgency_hold > 0.0f && sm.s_pre_seen) sm.s_urgency_decay *= 0.5f;
            if (p.out_conflict_margin > 0.0f && sm.s_pre_seen) sm.s_conflict_decay *= 0.5f;
            if (cur_spike_cnt > 0) sm.s_pre_seen = 1;

            float out_cur[SNN_MAX_C];
            for (int c = 0; c < C; ++c) out_cur[c] = sm.s_vec[c];

            if (p.out_lateral_inh > 0.0f) {
                float pos_sum = 0.0f;
                for (int c = 0; c < C; ++c) {
                    if (out_cur[c] > 0.0f) pos_sum += out_cur[c];
                }
                float inh = p.out_lateral_inh * (pos_sum / (float)C);
                for (int c = 0; c < C; ++c) out_cur[c] -= inh;
            }
            if (p.out_syn_beta > 0.0f) {
                float om = 1.0f - p.out_syn_beta;
                for (int c = 0; c < C; ++c) {
                    sm.s_out_syn[c] = sm.s_out_syn[c] * p.out_syn_beta + om * out_cur[c];
                    out_cur[c] = sm.s_out_syn[c];
                }
            }

            float out_v[SNN_MAX_C];
            for (int c = 0; c < C; ++c) {
                out_v[c] = sm.s_out_mem[c] * p.output_decay + out_cur[c];
            }

            const bool delib_ready = (p.post_onset_hops <= 0) ||
                                     ((sm.s_onset_t >= 0) && ((t - sm.s_onset_t) >= p.post_onset_hops));
            if (!delib_ready && t < T - 1) {
                for (int c = 0; c < C; ++c) sm.s_out_mem[c] = out_v[c];
                sm.s_simulated_steps = t + 1;
            } else {
                float eff_out_thr = (p.out_urgency_hold > 0.0f)
                                        ? (p.output_threshold * (1.0f + p.out_urgency_hold * sm.s_urgency_decay))
                                        : p.output_threshold;
                bool emitted_out[SNN_MAX_C];
                for (int c = 0; c < C; ++c) emitted_out[c] = (out_v[c] >= eff_out_thr);

                if (p.out_conflict_margin > 0.0f && t < T - 1 && C >= 2) {
                    float top1 = -1e30f, top2 = -1e30f;
                    for (int c = 0; c < C; ++c) {
                        if (out_v[c] > top1) {
                            top2 = top1;
                            top1 = out_v[c];
                        } else if (out_v[c] > top2) {
                            top2 = out_v[c];
                        }
                    }
                    float req_gap = p.output_threshold * p.out_conflict_margin * sm.s_conflict_decay;
                    if ((top1 - top2) < req_gap) {
                        for (int c = 0; c < C; ++c) emitted_out[c] = false;
                    }
                }

                for (int c = 0; c < C; ++c) {
                    if (emitted_out[c]) {
                        sm.s_out_mem[c] = out_v[c] - eff_out_thr;
                        sm.s_out_cnt[c] += 1.0f;
                        if (sm.s_first_steps[c] == T) sm.s_first_steps[c] = t;
                    } else {
                        sm.s_out_mem[c] = out_v[c];
                    }
                }

                bool new_dec = false;
                float eval_v[SNN_MAX_C];
                float cand_v[SNN_MAX_C];
                bool tie_mask[SNN_MAX_C];

                if (p.out_spike_target <= 1) {
                    for (int c = 0; c < C; ++c) {
                        if (emitted_out[c]) new_dec = true;
                        eval_v[c] = out_v[c];
                        cand_v[c] = emitted_out[c] ? out_v[c] : -1e30f;
                        tie_mask[c] = emitted_out[c];
                    }
                } else {
                    bool primary_dec = false;
                    bool reached_m[SNN_MAX_C];
                    float oc_sum = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        reached_m[c] = emitted_out[c] && (sm.s_out_cnt[c] >= (float)p.out_spike_target);
                        if (reached_m[c]) primary_dec = true;
                        oc_sum += sm.s_out_cnt[c];
                    }
                    bool fallback_dec = (t == T - 1) && (!primary_dec) && (oc_sum > 0.0f);
                    new_dec = primary_dec || fallback_dec;
                    for (int c = 0; c < C; ++c) {
                        bool ec = primary_dec ? reached_m[c] : (sm.s_out_cnt[c] > 0.0f);
                        tie_mask[c] = ec;
                        eval_v[c] = sm.s_out_cnt[c] * p.output_threshold + sm.s_out_mem[c];
                        cand_v[c] = ec ? (sm.s_out_cnt[c] * 100.0f + sm.s_out_mem[c]) : -1e30f;
                    }
                }

                sm.s_simulated_steps = t + 1;

                if (new_dec) {
                    int winner = 0;
                    float best_cv = cand_v[0];
                    for (int c = 1; c < C; ++c) {
                        if (cand_v[c] > best_cv) {
                            best_cv = cand_v[c];
                            winner = c;
                        }
                    }
                    if (track_rival && C >= 2) {
                        int top1_i = 0, top2_i = 1;
                        float top1_v = eval_v[0], top2_v = eval_v[1];
                        if (top2_v > top1_v) {
                            float tv = top1_v; top1_v = top2_v; top2_v = tv;
                            int ti = top1_i; top1_i = top2_i; top2_i = ti;
                        }
                        for (int c = 2; c < C; ++c) {
                            float ev = eval_v[c];
                            if (ev > top1_v) {
                                top2_v = top1_v; top2_i = top1_i;
                                top1_v = ev; top1_i = c;
                            } else if (ev > top2_v) {
                                top2_v = ev; top2_i = c;
                            }
                        }
                        float gap = top1_v - top2_v;
                        sm.s_rival_gap = gap > 0.0f ? gap : 0.0f;
                        if (track_rival1) {
                            sm.s_rival_idx = (top1_i == winner) ? top2_i : top1_i;
                            sm.s_rival_v = (top1_i == winner) ? top2_v : top1_v;
                        }
                        if (p.out_d2_surround > 0.0f) {
                            for (int c = 0; c < C; ++c) sm.s_dec_voltages[c] = eval_v[c];
                        }
                    }
                    int n_ties = 0, n_exact = 0;
                    for (int c = 0; c < C; ++c) {
                        if (tie_mask[c]) {
                            n_ties++;
                            if (cand_v[c] == best_cv) n_exact++;
                        }
                    }
                    sm.s_prediction = winner;
                    sm.s_decision_step = t;
                    sm.s_ties = (n_ties > 1) ? 1 : 0;
                    sm.s_exact_ties = (n_exact > 1) ? 1 : 0;
                    sm.s_stop_flag = 1;
                } else if (p.post_onset_hops > 0 && t == T - 1 && C >= 1) {
                    int best_c = 0;
                    float best_v = out_v[0];
                    for (int c = 1; c < C; ++c) {
                        if (out_v[c] > best_v) {
                            best_v = out_v[c];
                            best_c = c;
                        }
                    }
                    sm.s_rival_idx = best_c;
                    sm.s_rival_v = best_v;
                    if (p.out_d2_surround > 0.0f) {
                        for (int c = 0; c < C; ++c) sm.s_dec_voltages[c] = out_v[c];
                    }
                }
            }
        }
        __syncthreads();

        if (sm.s_stop_flag) {
            nr.elig_at_dec = nr.pre_trace;
            break;
        }
        if (p.post_onset_hops > 0 && t == T - 1 && sm.s_prediction < 0) {
            nr.elig_at_dec = nr.pre_trace;
        }

        if (tid < cur_spike_cnt) {
            fw.s_prev_spikes[tid] = fw.s_cur_spikes[tid];
        }
        prev_spike_cnt = cur_spike_cnt;
        __syncthreads();
    }

    int tail_steps = T - 1 - sm.s_decision_step;
    if (tail_steps < 0) tail_steps = 0;
    float tail_factor = powf(p.eligibility_decay, (float)tail_steps);
    nr.eligibility = (tid < H) ? (nr.elig_at_dec * tail_factor) : 0.0f;
    __syncthreads();
}

template <int BLOCK_THREADS>
__device__ void device_apply_homeo_floor(
    float* __restrict__ W_rec_T,
    float* __restrict__ rec_row_l1,
    const float* __restrict__ rec_l1_budget,
    const SNNParams& p,
    SharedSampleMem<BLOCK_THREADS>& sm
) {
    if (p.rec_homeo_floor <= 0.0f) return;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int H = p.H;
    const int H_pad = p.H_pad;
    auto& up = sm.phase_mem.upd;

    bool need = false;
    float my_scale = 1.0f;
    if (tid < H) {
        float ft = rec_l1_budget[tid] * p.rec_homeo_floor;
        float cur = rec_row_l1[tid];
        if (cur < ft) {
            need = true;
            float ft_c = fmaxf(ft, 1e-12f);
            float lr_log = fminf(fmaxf(logf(ft_c) - logf(cur + 1e-12f), 0.0f), 2.0f);
            my_scale = expf(0.025f * lr_log);
        }
    }
    int n_boost = deterministic_compact_idx<NUM_WARPS>(need, tid, sm.s_warp_cnt, up.s_rows);
    if (n_boost == 0) return;

    sm.s_vec[tid] = my_scale;
    __syncthreads();
    if (tid < n_boost) {
        up.s_gain[tid] = sm.s_vec[up.s_rows[tid]];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int base = 0; base < n_boost; base += 64) {
        int chunk = min(64, n_boost - base);
        for (int c = lane; c < chunk; c += 32) {
            up.s_partial_l1[warp][c] = 0.0f;
        }
        __syncthreads();
        for (int pre = warp; pre < H; pre += NUM_WARPS) {
            float* row_ptr = W_rec_T + (size_t)pre * H_pad;
            for (int c = lane; c < chunk; c += 32) {
                int r = base + c;
                int h = up.s_rows[r];
                float v = (!p.allow_self && pre == h) ? 0.0f : (row_ptr[h] * up.s_gain[r]);
                row_ptr[h] = v;
                up.s_partial_l1[warp][c] += fabsf(v);
            }
        }
        __syncthreads();
        if (tid < chunk) {
            float sum_l1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) sum_l1 += up.s_partial_l1[w][tid];
            rec_row_l1[up.s_rows[base + tid]] = sum_l1;
        }
        __syncthreads();
    }
}

template <int BLOCK_THREADS>
__device__ void device_update_weights(
    float* __restrict__ W_in_T,
    float* __restrict__ W_rec_T,
    float* __restrict__ W_out,
    const float* __restrict__ base_b,
    const float* __restrict__ rec_l1_budget,
    float* __restrict__ rec_row_l1,
    int32_t target,
    const SNNParams& p,
    SharedSampleMem<BLOCK_THREADS>& sm,
    const NeuronRegs<BLOCK_THREADS>& nr,
    float reg_b,
    EpochStats* d_stats
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = p.D;
    const int H = p.H;
    const int H_pad = p.H_pad;
    const int C = p.C;
    const float inv_eff = 1.0f / (float)sm.s_effective_steps;
    const bool correct = (sm.s_prediction >= 0) && (sm.s_prediction == target);
    auto& up = sm.phase_mem.upd;

    float hidden_mod = 0.0f;
    if (p.in_err_ach > 0.0f) {
        hidden_mod = correct ? p.global_reward_pos : (p.in_err_ach * p.global_reward_pos);
    } else {
        hidden_mod = correct ? p.global_reward_pos : 0.0f;
    }

    double lr_in_d = (double)p.lr_in;
    double lr_out_d = (double)p.lr_out;
    if (p.rpe_rival_tau > 0.0f && correct) {
        double rpe_scale = fmax((double)p.rpe_min_floor, exp(-(double)sm.s_rival_gap / (double)p.rpe_rival_tau));
        lr_in_d *= rpe_scale;
        lr_out_d *= rpe_scale;
    }
    const float lr_in = (float)lr_in_d;
    const float lr_out = (float)lr_out_d;
    const int out_only_start = p.use_port ? (H - p.n_spec) : H;
    const int in_only_start = p.use_port ? (H - 2 * p.n_spec) : H;

    if (lr_in > 0.0f && hidden_mod != 0.0f) {
        bool row_act = (tid < out_only_start) && (nr.hidden_count > 0.0f);
        int n_rows = deterministic_compact_idx<NUM_WARPS>(row_act, tid, sm.s_warp_cnt, up.s_rows);
        if (n_rows > 0) {
            float max_hc_v = -1e30f;
            if (p.in_winner_spec > 0.0f) {
                max_hc_v = block_reduce_max<NUM_WARPS>(row_act ? nr.last_step_v : -1e30f, sm.s_warp);
            }
            // Full 24-bit mantissa precision: w + (gain * xi - rlr_damp * w), avoiding 1.0f - eps truncation!
            float my_gain = 0.0f, my_rlr_damp = 0.0f;
            if (row_act) {
                float yh = nr.hidden_count * inv_eff;
                float spec_gate = 1.0f;
                if (p.in_winner_spec > 0.0f) {
                    float rel_v = (max_hc_v > 1e-6f) ? fmaxf(0.0f, nr.last_step_v / max_hc_v) : 1.0f;
                    float r2 = rel_v * rel_v;
                    spec_gate = (1.0f - p.in_winner_spec) + p.in_winner_spec * (r2 * r2);
                }
                float rlr = lr_in * reg_b * spec_gate;
                my_gain = rlr * (p.coeff * hidden_mod * yh);
                my_rlr_damp = rlr * (p.coeff * p.beta_in * fabsf(hidden_mod) * (yh * yh));
            }
            sm.s_vec[tid] = my_gain;
            sm.s_vec2[tid] = my_rlr_damp;
            __syncthreads();
            if (tid < n_rows) {
                int h = up.s_rows[tid];
                up.s_gain[tid] = sm.s_vec[h];
                up.s_decay[tid] = sm.s_vec2[h];  // stores rlr_damp (> 0)
            }
            __syncthreads();

            for (int i = warp; i < D; i += NUM_WARPS) {
                float* w_in_row = W_in_T + (size_t)i * H_pad;
                float xi = sm.s_input_sum[i] * inv_eff;
                if (xi != 0.0f) {
                    for (int r = lane; r < n_rows; r += 32) {
                        int h = up.s_rows[r];
                        float w = w_in_row[h];
                        w_in_row[h] = w + (up.s_gain[r] * xi - up.s_decay[r] * w);
                    }
                } else {
                    for (int r = lane; r < n_rows; r += 32) {
                        int h = up.s_rows[r];
                        float w = w_in_row[h];
                        w_in_row[h] = w - up.s_decay[r] * w;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (lr_out > 0.0f) {
        float elig_sum = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.eligibility : 0.0f, sm.s_warp);

        if (tid == 0) {
            const bool valid = (sm.s_prediction >= 0) && (sm.s_prediction < C);
            const bool has_elig = (elig_sum > 0.0f);
            for (int c = 0; c < C; ++c) sm.s_modulation[c] = 0.0f;
            sm.s_target_corr = 0;

            if (valid && has_elig) {
                sm.s_modulation[sm.s_prediction] = correct ? p.global_reward_pos : -p.global_reward_neg;
                if (p.correct_class_boost_on_error > 0.0f && !correct) {
                    sm.s_target_corr = 1;
                    sm.s_modulation[target] += p.correct_class_boost_on_error;
                }
                if ((p.out_rival_ltd > 0.0f || p.out_d2_surround > 0.0f) && correct) {
                    double tau = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                    double surprise = exp(-(double)sm.s_rival_gap / tau);
                    double rpe_div = (p.rpe_rival_tau > 0.0f)
                                         ? fmax(fmax(1e-4, (double)p.rpe_min_floor), surprise)
                                         : 1.0;
                    if (p.out_rival_ltd > 0.0f && sm.s_rival_v > 0.0f && sm.s_rival_idx != sm.s_prediction) {
                        double vr = fmin(1.0, fmax(0.0, (double)sm.s_rival_v / (double)p.output_threshold));
                        sm.s_modulation[sm.s_rival_idx] -= (float)((double)p.out_rival_ltd * (surprise / rpe_div) * vr);
                    }
                    if (p.out_d2_surround > 0.0f) {
                        double scale_surr = (double)p.out_d2_surround * (surprise / rpe_div);
                        for (int c = 0; c < C; ++c) {
                            if (c == sm.s_prediction || (p.out_rival_ltd > 0.0f && c == sm.s_rival_idx)) continue;
                            double vc = (double)sm.s_dec_voltages[c];
                            if (vc > 0.0) {
                                double vr = fmin(1.0, vc / (double)p.output_threshold);
                                sm.s_modulation[c] -= (float)(scale_surr * (vr * vr));
                            }
                        }
                    }
                }
            } else if (p.post_onset_hops > 0 && !valid && has_elig && p.correct_class_boost_on_error > 0.0f) {
                sm.s_target_corr = 1;
                sm.s_modulation[target] += p.correct_class_boost_on_error;
            }
            int n_ac = 0;
            for (int c = 0; c < C; ++c) {
                if (sm.s_modulation[c] != 0.0f) sm.s_act_cls[n_ac++] = (int16_t)c;
            }
            sm.s_n_act_cls = n_ac;
            if (n_ac > 0) {
                d_stats->successful_output_update_calls += 1;
                d_stats->active_row_update_events += n_ac;
                if (sm.s_target_corr) d_stats->target_correction_samples += 1;
            }
        }
        __syncthreads();

        int n_act_cls = sm.s_n_act_cls;
        if (n_act_cls > 0 && tid < H) {
            bool is_in_only = (p.use_port && tid >= in_only_start && tid < out_only_start);
            float my_elig = nr.eligibility;
            float col_lr = lr_out * reg_b;
            for (int ci = 0; ci < n_act_cls; ++ci) {
                int c = sm.s_act_cls[ci];
                float* w_row = W_out + (size_t)c * H_pad;
                if (is_in_only) {
                    w_row[tid] = 0.0f;
                    continue;
                }
                float mod_c = sm.s_modulation[c];
                float out_rate_c = sm.s_out_cnt[c] * inv_eff;
                float damp_c = p.coeff * p.beta_out * fabsf(mod_c) * (out_rate_c * out_rate_c);
                float raw_d = p.coeff * mod_c * my_elig;
                float w = w_row[tid];
                float soft_d = (raw_d >= 0.0f) ? (raw_d * (p.w_max - w)) : (raw_d * (w - p.w_min));
                float cand = w + col_lr * (soft_d - damp_c * w);
                w_row[tid] = fminf(fmaxf(cand, p.w_min), p.w_max);
            }
        }
        __syncthreads();
    }

    if (p.lr_rec <= 0.0f || p.global_reward_pos <= 0.0f) return;
    const int used_steps = sm.s_simulated_steps;

    uint64_t my_pre_mask = (tid < H) ? sm.s_pre_act_mask[tid] : 0ULL;
    uint32_t lo_or = (uint32_t)(my_pre_mask & 0xffffffffULL);
    uint32_t hi_or = (uint32_t)(my_pre_mask >> 32);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        lo_or |= __shfl_down_sync(0xffffffff, lo_or, offset);
        hi_or |= __shfl_down_sync(0xffffffff, hi_or, offset);
    }
    if (lane == 0) {
        up.s_post_mask[warp] = ((uint64_t)hi_or << 32) | (uint64_t)lo_or;
    }
    __syncthreads();
    if (tid == 0) {
        uint64_t all_m = 0ULL;
        for (int w = 0; w < NUM_WARPS; ++w) all_m |= up.s_post_mask[w];
        up.s_post_mask[0] = all_m;
    }
    __syncthreads();
    const uint64_t active_t_mask = up.s_post_mask[0];
    __syncthreads();

    if (p.post_onset_hops > 0) {
        if (used_steps < 2 || active_t_mask == 0ULL) return;
        const int n_act_t = __popcll(active_t_mask);

        double rpe_s = 1.0;
        if (p.rpe_rival_tau > 0.0f && correct) {
            rpe_s = fmax((double)p.rpe_min_floor, exp(-(double)sm.s_rival_gap / (double)p.rpe_rival_tau));
        }

        if (p.rec_err_apical > 0.0f) {
            const float btsp_margin = 0.80f;
            const bool need_btsp = (!correct) || (sm.s_rival_gap < btsp_margin * p.output_threshold);
            if (!need_btsp) return;

            const int rival = correct ? sm.s_rival_idx
                                      : ((sm.s_prediction >= 0 && sm.s_prediction < C && sm.s_prediction != target)
                                             ? sm.s_prediction
                                             : sm.s_rival_idx);
            const bool has_rival = (rival >= 0 && rival < C && rival != target);
            float my_apical = 0.0f;
            if (tid < H) {
                my_apical = W_out[(size_t)target * H_pad + tid] -
                            (has_rival ? W_out[(size_t)rival * H_pad + tid] : 0.0f);
            }
            float amax = block_reduce_max<NUM_WARPS>((tid < H) ? fabsf(my_apical) : 0.0f, sm.s_warp);
            if (amax <= 1e-8f) return;
            float apical_n = (tid < H) ? (my_apical / amax) : 0.0f;

            float my_recruit = 0.0f;
            if (p.rec_err_recruit > 0.0f) {
                const int r_start = p.use_port ? out_only_start : 0;
                const int k_rec_q = p.use_port ? min(p.n_spec, p.k) : p.k;
                bool rc_cand = (tid >= r_start && tid < H && apical_n > 0.10f);
                float rc_score = rc_cand ? (nr.last_rec_v + 0.05f * apical_n) : -1e30f;
                int n_rc = deterministic_compact_idx<NUM_WARPS>(rc_cand, tid, sm.s_warp_cnt, sm.s_elig_idx);
                if (n_rc > 0) {
                    sm.s_vec[tid] = rc_score;
                    __syncthreads();
                    if (rc_cand) {
                        int higher = 0;
                        for (int j = 0; j < n_rc; ++j) {
                            int ij = sm.s_elig_idx[j];
                            float sj = sm.s_vec[ij];
                            higher += (sj > rc_score) || (sj == rc_score && ij < tid);
                        }
                        if (higher < k_rec_q) my_recruit = apical_n;
                    }
                    __syncthreads();
                }
            }

            const float urg_scale = (!correct) ? 1.0f : (float)rpe_s;
            double eff_lr_d = (double)p.lr_rec * (double)p.rec_err_apical * (double)urg_scale *
                              ((double)p.global_reward_pos / fmax(1.0, (double)sm.s_effective_steps));
            if (p.rec_ne_boost > 0.0f) eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
            if (correct && p.rec_surprise_boost > 0.0f) {
                double tau_s = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * exp(-(double)sm.s_rival_gap / tau_s));
            }
            const float eff_lr = (float)eff_lr_d;

            bool row_nz = false;
            float val_spiked = 0.0f;
            float val_silent = 0.0f;
            uint64_t p_act = nr.post_step_mask & active_t_mask;

            if (tid < H && !(p.use_port && tid >= in_only_start && tid < out_only_start)) {
                int n_sp = __popcll(p_act);
                int n_si = n_act_t - n_sp;
                float tv1 = apical_n;
                float tv0 = p.rec_err_recruit * my_recruit;
                row_nz = ((n_sp > 0 && tv1 != 0.0f) || (n_si > 0 && tv0 != 0.0f));
                if (row_nz) {
                    float rlr = eff_lr * reg_b * p.coeff;
                    val_spiked = rlr * tv1;
                    val_silent = rlr * tv0;
                }
            }

            int n_rows = deterministic_compact_idx<NUM_WARPS>(row_nz, tid, sm.s_warp_cnt, up.s_rows);
            if (n_rows == 0) return;

            sm.s_vec[tid] = val_spiked;
            sm.s_vec2[tid] = val_silent;
            up.s_post_mask[tid] = p_act;
            __syncthreads();

            uint64_t comp_pmask = (tid < n_rows) ? up.s_post_mask[up.s_rows[tid]] : 0ULL;
            __syncthreads();
            if (tid < n_rows) {
                int h = up.s_rows[tid];
                up.s_gain[tid] = sm.s_vec[h];
                up.s_gain0[tid] = sm.s_vec2[h];
                up.s_post_mask[tid] = comp_pmask;
            }
            __syncthreads();

            const float lo_lim = -p.rec_signed_limit;
            const float hi_lim = p.w_max;

            for (int base = 0; base < n_rows; base += 64) {
                int chunk = min(64, n_rows - base);
                if (p.rec_homeo_floor > 0.0f) {
                    for (int c = lane; c < chunk; c += 32) up.s_partial_l1[warp][c] = 0.0f;
                }
                __syncthreads();

                for (int pre = warp; pre < H; pre += NUM_WARPS) {
                    uint64_t qmask = sm.s_pre_act_mask[pre] & active_t_mask;
                    if (qmask == 0ULL) {
                        if (p.rec_homeo_floor > 0.0f) {
                            const float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                            for (int c = lane; c < chunk; c += 32) {
                                up.s_partial_l1[warp][c] += fabsf(w_rec_row[up.s_rows[base + c]]);
                            }
                        }
                        continue;
                    }
                    float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                    for (int c = lane; c < chunk; c += 32) {
                        int r = base + c;
                        int h = up.s_rows[r];
                        if (!p.allow_self && pre == h) {
                            w_rec_row[h] = 0.0f;
                            continue;
                        }
                        uint64_t pm = up.s_post_mask[r];
                        int cnt1 = __popcll(qmask & pm);
                        int cnt0 = __popcll(qmask & (~pm));
                        float vs = up.s_gain[r];
                        float v0 = up.s_gain0[r];
                        float d = (float)cnt1 * vs + (float)cnt0 * v0;
                        float abs_d = (float)cnt1 * fabsf(vs) + (float)cnt0 * fabsf(v0);
                        float w = w_rec_row[h];
                        float sd = (d >= 0.0f) ? (d * (hi_lim - w)) : (d * (w - lo_lim));
                        float cand = fminf(fmaxf(w + sd - (p.beta_rec * abs_d) * w, lo_lim), hi_lim);
                        w_rec_row[h] = cand;
                        if (p.rec_homeo_floor > 0.0f) up.s_partial_l1[warp][c] += fabsf(cand);
                    }
                }
                __syncthreads();
                if (p.rec_homeo_floor > 0.0f && tid < chunk) {
                    float sum_l1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) sum_l1 += up.s_partial_l1[w][tid];
                    rec_row_l1[up.s_rows[base + tid]] = sum_l1;
                }
                __syncthreads();
            }
            if (p.rec_homeo_floor > 0.0f) {
                device_apply_homeo_floor<BLOCK_THREADS>(W_rec_T, rec_row_l1, rec_l1_budget, p, sm);
            }
            return;
        } else if (correct) {
            double eff_lr_d = (double)p.lr_rec * rpe_s *
                              ((double)p.global_reward_pos / fmax(1.0, (double)sm.s_effective_steps));
            if (p.rec_ne_boost > 0.0f) eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
            if (p.rec_surprise_boost > 0.0f) {
                double tau_s = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * exp(-(double)sm.s_rival_gap / tau_s));
            }
            const float eff_lr = (float)eff_lr_d;
            uint64_t p_act = nr.post_step_mask & active_t_mask;
            bool row_act = (tid < H) && (p_act != 0ULL);
            int n_rows = deterministic_compact_idx<NUM_WARPS>(row_act, tid, sm.s_warp_cnt, up.s_rows);
            if (n_rows == 0) return;

            sm.s_vec[tid] = row_act ? (eff_lr * reg_b * p.coeff) : 0.0f;
            up.s_post_mask[tid] = p_act;
            __syncthreads();
            uint64_t comp_pmask = (tid < n_rows) ? up.s_post_mask[up.s_rows[tid]] : 0ULL;
            __syncthreads();
            if (tid < n_rows) {
                int h = up.s_rows[tid];
                up.s_gain[tid] = sm.s_vec[h];
                up.s_post_mask[tid] = comp_pmask;
            }
            __syncthreads();

            const bool do_clamp = (p.rec_signed_limit > 0.0f);
            const float lo_lim = -p.rec_signed_limit;
            const float hi_lim = p.w_max;

            for (int base = 0; base < n_rows; base += 64) {
                int chunk = min(64, n_rows - base);
                if (p.rec_homeo_floor > 0.0f) {
                    for (int c = lane; c < chunk; c += 32) up.s_partial_l1[warp][c] = 0.0f;
                }
                __syncthreads();
                for (int pre = warp; pre < H; pre += NUM_WARPS) {
                    uint64_t qmask = sm.s_pre_act_mask[pre] & active_t_mask;
                    if (qmask == 0ULL) {
                        if (p.rec_homeo_floor > 0.0f) {
                            const float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                            for (int c = lane; c < chunk; c += 32) {
                                up.s_partial_l1[warp][c] += fabsf(w_rec_row[up.s_rows[base + c]]);
                            }
                        }
                        continue;
                    }
                    float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                    for (int c = lane; c < chunk; c += 32) {
                        int r = base + c;
                        int h = up.s_rows[r];
                        if (!p.allow_self && pre == h) {
                            w_rec_row[h] = 0.0f;
                            continue;
                        }
                        int pair_cnt = __popcll(qmask & up.s_post_mask[r]);
                        float w = w_rec_row[h];
                        float cand = w;
                        if (pair_cnt > 0) {
                            float g = (float)pair_cnt * up.s_gain[r];
                            cand = w + g - (p.beta_rec * g) * w;
                            if (do_clamp) cand = fminf(fmaxf(cand, lo_lim), hi_lim);
                            w_rec_row[h] = cand;
                        }
                        if (p.rec_homeo_floor > 0.0f) up.s_partial_l1[warp][c] += fabsf(cand);
                    }
                }
                __syncthreads();
                if (p.rec_homeo_floor > 0.0f && tid < chunk) {
                    float sum_l1 = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) sum_l1 += up.s_partial_l1[w][tid];
                    rec_row_l1[up.s_rows[base + tid]] = sum_l1;
                }
                __syncthreads();
            }
            if (p.rec_homeo_floor > 0.0f) {
                device_apply_homeo_floor<BLOCK_THREADS>(W_rec_T, rec_row_l1, rec_l1_budget, p, sm);
            }
        }
        return;
    }

    if (!correct) {
        if (p.rec_err_apical <= 0.0f || used_steps < 2 || active_t_mask == 0ULL) return;
        const int n_act_t = __popcll(active_t_mask);

        const bool has_wrong_pred = (sm.s_prediction >= 0 && sm.s_prediction < C && sm.s_prediction != target);
        float my_apical = 0.0f;
        if (tid < H) {
            my_apical = W_out[(size_t)target * H_pad + tid] -
                        (has_wrong_pred ? W_out[(size_t)sm.s_prediction * H_pad + tid] : 0.0f);
        }
        float amax = block_reduce_max<NUM_WARPS>((tid < H) ? fabsf(my_apical) : 0.0f, sm.s_warp);
        if (amax <= 1e-8f) return;
        float apical_n = (tid < H) ? (my_apical / amax) : 0.0f;

        float my_recruit = 0.0f;
        if (p.rec_err_recruit > 0.0f) {
            float basal = 0.0f;
            if (tid < H) {
                for (int i = 0; i < D; ++i) {
                    float ir = sm.s_input_sum[i] * inv_eff;
                    if (ir > 0.0f) {
                        basal += ir * W_in_T[(size_t)i * H_pad + tid];
                    }
                }
                basal = fmaxf(basal, 0.0f);
            }
            float bmax = block_reduce_max<NUM_WARPS>((tid < H) ? basal : 0.0f, sm.s_warp);
            float rc_score = 0.0f;
            if (tid < H) {
                float bg = 1.0f;
                if (bmax > 1e-8f) {
                    bg = (p.use_port && tid >= out_only_start) ? 1.0f : (0.15f + 0.85f * (basal / bmax));
                }
                rc_score = fmaxf(apical_n, 0.0f) * bg;
                sm.s_elig_score[tid] = rc_score;
            }
            __syncthreads();
            if (tid < H) {
                int higher = 0;
                for (int j = 0; j < H; ++j) {
                    float sj = sm.s_elig_score[j];
                    higher += (sj > rc_score) || (sj == rc_score && j < tid);
                }
                if (higher < p.k) my_recruit = rc_score;
            }
            __syncthreads();
        }

        const float step_w = (1.0f / fmaxf(1.0f, (float)sm.s_effective_steps)) * p.global_reward_pos;
        float eff_lr = p.lr_rec * p.rec_err_apical;
        if (p.rec_ne_boost > 0.0f) eff_lr *= (1.0f + p.rec_ne_boost);

        bool row_nz = false;
        float val_spiked = 0.0f;
        float val_silent = 0.0f;
        float my_rlr_damp = 0.0f;
        uint64_t p_act = nr.post_step_mask & active_t_mask;

        if (tid < H) {
            int n_sp = __popcll(p_act);
            int n_si = n_act_t - n_sp;
            float tv1 = apical_n;
            float tv0 = p.rec_err_recruit * my_recruit;
            row_nz = ((n_sp > 0 && tv1 != 0.0f) || (n_si > 0 && tv0 != 0.0f));
            if (row_nz) {
                float sq_sum = (float)n_sp * (tv1 * tv1) + (float)n_si * (tv0 * tv0);
                float rlr = eff_lr * reg_b;
                float scale_hw = rlr * (p.coeff * step_w);
                val_spiked = tv1 * scale_hw;
                val_silent = tv0 * scale_hw;
                my_rlr_damp = rlr * (p.coeff * p.beta_rec * (sq_sum * step_w));
            }
        }

        int n_rows = deterministic_compact_idx<NUM_WARPS>(row_nz, tid, sm.s_warp_cnt, up.s_rows);
        if (n_rows == 0) return;

        sm.s_vec[tid] = val_spiked;
        sm.s_vec2[tid] = val_silent;
        sm.s_elig_score[tid] = my_rlr_damp;
        up.s_post_mask[tid] = p_act;
        __syncthreads();

        uint64_t comp_pmask = (tid < n_rows) ? up.s_post_mask[up.s_rows[tid]] : 0ULL;
        __syncthreads();
        if (tid < n_rows) {
            int h = up.s_rows[tid];
            up.s_gain[tid] = sm.s_vec[h];
            up.s_gain0[tid] = sm.s_vec2[h];
            up.s_decay[tid] = sm.s_elig_score[h];  // rlr_damp
            up.s_post_mask[tid] = comp_pmask;
        }
        __syncthreads();

        const float lo_lim = -p.rec_signed_limit;
        const float hi_lim = p.w_max;

        for (int base = 0; base < n_rows; base += 64) {
            int chunk = min(64, n_rows - base);
            for (int c = lane; c < chunk; c += 32) up.s_partial_l1[warp][c] = 0.0f;
            __syncthreads();

            for (int pre = warp; pre < H; pre += NUM_WARPS) {
                float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                uint64_t qmask = sm.s_pre_act_mask[pre] & active_t_mask;
                if (qmask == 0ULL) {
                    for (int c = lane; c < chunk; c += 32) {
                        int r = base + c;
                        int h = up.s_rows[r];
                        float w = w_rec_row[h];
                        float cand = (!p.allow_self && pre == h) ? 0.0f : (w - up.s_decay[r] * w);
                        cand = fminf(fmaxf(cand, lo_lim), hi_lim);
                        if (!p.allow_self && pre == h) cand = 0.0f;
                        w_rec_row[h] = cand;
                        up.s_partial_l1[warp][c] += fabsf(cand);
                    }
                } else {
                    for (int c = lane; c < chunk; c += 32) {
                        int r = base + c;
                        int h = up.s_rows[r];
                        if (!p.allow_self && pre == h) {
                            w_rec_row[h] = 0.0f;
                            continue;
                        }
                        uint64_t pm = up.s_post_mask[r];
                        int cnt1 = __popcll(qmask & pm);
                        int cnt0 = __popcll(qmask & (~pm));
                        float w = w_rec_row[h];
                        float cand = w + ((float)cnt1 * up.s_gain[r] + (float)cnt0 * up.s_gain0[r] - up.s_decay[r] * w);
                        cand = fminf(fmaxf(cand, lo_lim), hi_lim);
                        w_rec_row[h] = cand;
                        up.s_partial_l1[warp][c] += fabsf(cand);
                    }
                }
            }
            __syncthreads();
            if (tid < chunk) {
                float sum_l1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) sum_l1 += up.s_partial_l1[w][tid];
                rec_row_l1[up.s_rows[base + tid]] = sum_l1;
            }
            __syncthreads();
        }

        device_apply_homeo_floor<BLOCK_THREADS>(W_rec_T, rec_row_l1, rec_l1_budget, p, sm);
        return;
    }

    const bool has_rec_pre = (active_t_mask != 0ULL);
    double eff_lr_d = (double)p.lr_rec;
    if (p.rec_ne_boost > 0.0f && has_rec_pre) {
        eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
    }
    if (p.rec_surprise_boost > 0.0f && has_rec_pre) {
        double tau = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
        eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * exp(-(double)sm.s_rival_gap / tau));
    }
    const float eff_lr = (float)eff_lr_d;
    const float step_weight = inv_eff * p.global_reward_pos;

    bool row_act = (tid < H) && (nr.hidden_count > 0.0f);
    int n_rows = deterministic_compact_idx<NUM_WARPS>(row_act, tid, sm.s_warp_cnt, up.s_rows);
    if (n_rows == 0) return;

    float my_gain = 0.0f, my_rlr_damp = 0.0f;
    if (row_act) {
        int n_with_pre = __popcll(nr.post_step_mask & active_t_mask);
        int n_idle_pre = __popcll(nr.post_step_mask & (~active_t_mask));
        float damp_rate = ((float)n_with_pre + p.rec_oja_idle_gamma * (float)n_idle_pre) * step_weight;
        float rlr = eff_lr * reg_b;
        my_gain = rlr * (p.coeff * step_weight);
        my_rlr_damp = rlr * (p.coeff * p.beta_rec * damp_rate);
    }

    sm.s_vec[tid] = my_gain;
    sm.s_vec2[tid] = my_rlr_damp;
    up.s_post_mask[tid] = nr.post_step_mask;
    __syncthreads();
    uint64_t comp_pmask = (tid < n_rows) ? up.s_post_mask[up.s_rows[tid]] : 0ULL;
    __syncthreads();
    if (tid < n_rows) {
        int h = up.s_rows[tid];
        up.s_gain[tid] = sm.s_vec[h];
        up.s_decay[tid] = sm.s_vec2[h];  // rlr_damp
        up.s_post_mask[tid] = comp_pmask;
    }
    __syncthreads();

    const bool do_clamp = (p.rec_err_apical > 0.0f) || (p.rec_signed_limit > 0.0f);
    const float lo_lim = -p.rec_signed_limit;
    const float hi_lim = p.w_max;

    for (int base = 0; base < n_rows; base += 64) {
        int chunk = min(64, n_rows - base);
        for (int c = lane; c < chunk; c += 32) up.s_partial_l1[warp][c] = 0.0f;
        __syncthreads();

        for (int pre = warp; pre < H; pre += NUM_WARPS) {
            float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
            uint64_t qmask = sm.s_pre_act_mask[pre];
            if (qmask == 0ULL) {
                for (int c = lane; c < chunk; c += 32) {
                    int r = base + c;
                    int h = up.s_rows[r];
                    if (!p.allow_self && pre == h) {
                        w_rec_row[h] = 0.0f;
                        continue;
                    }
                    float w = w_rec_row[h];
                    float cand = w - up.s_decay[r] * w;
                    if (do_clamp) cand = fminf(fmaxf(cand, lo_lim), hi_lim);
                    w_rec_row[h] = cand;
                    up.s_partial_l1[warp][c] += fabsf(cand);
                }
            } else {
                for (int c = lane; c < chunk; c += 32) {
                    int r = base + c;
                    int h = up.s_rows[r];
                    if (!p.allow_self && pre == h) {
                        w_rec_row[h] = 0.0f;
                        continue;
                    }
                    int pair_cnt = __popcll(qmask & up.s_post_mask[r]);
                    float w = w_rec_row[h];
                    float cand = w + ((float)pair_cnt * up.s_gain[r] - up.s_decay[r] * w);
                    if (do_clamp) cand = fminf(fmaxf(cand, lo_lim), hi_lim);
                    w_rec_row[h] = cand;
                    up.s_partial_l1[warp][c] += fabsf(cand);
                }
            }
        }
        __syncthreads();
        if (tid < chunk) {
            float sum_l1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) sum_l1 += up.s_partial_l1[w][tid];
            rec_row_l1[up.s_rows[base + tid]] = sum_l1;
        }
        __syncthreads();
    }

    device_apply_homeo_floor<BLOCK_THREADS>(W_rec_T, rec_row_l1, rec_l1_budget, p, sm);
}

template <int BLOCK_THREADS>
__device__ void device_accumulate_online_stats(
    int32_t target,
    const SNNParams& p,
    SharedSampleMem<BLOCK_THREADS>& sm,
    const NeuronRegs<BLOCK_THREADS>& nr,
    int32_t& reg_winner_cnt,
    EpochStats* d_stats
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int tid = threadIdx.x;
    const int D = p.D;
    const int H = p.H;
    const int C = p.C;
    const int T = p.T;
    const float inv_eff = 1.0f / (float)sm.s_effective_steps;

    if (tid < H && nr.hidden_count > 0.0f) {
        reg_winner_cnt += 1;
    }

    float rec_pre_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.rec_pre_sum : 0.0f, sm.s_warp);
    float hid_cnt_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.hidden_count : 0.0f, sm.s_warp);
    float cand_cnt_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.candidate_count : 0.0f, sm.s_warp);
    float hid_pos_s = block_reduce_sum<NUM_WARPS>((tid < H && nr.hidden_count > 0.0f) ? 1.0f : 0.0f, sm.s_warp);

    float in_local = 0.0f;
    for (int i = tid; i < D; i += BLOCK_THREADS) in_local += sm.s_input_sum[i];
    float in_sum_s = block_reduce_sum<NUM_WARPS>(in_local, sm.s_warp);

    if (tid == 0) {
        d_stats->total += 1;
        d_stats->effective_step_sum += sm.s_effective_steps;
        d_stats->effective_step_histogram[sm.s_effective_steps - 1] += 1;
        if (sm.s_exact_ties) d_stats->first_spike_exact_tie_count += 1;

        if (sm.s_prediction >= 0) {
            d_stats->decision_count += 1;
            d_stats->timed_decision_count += 1;
            d_stats->decision_step_sum += (sm.s_decision_step + 1);
            d_stats->decision_step_histogram[sm.s_decision_step] += 1;
            d_stats->class_decision_counts[sm.s_prediction] += 1;
            if (sm.s_prediction == target) d_stats->correct += 1;
            if (sm.s_ties) d_stats->first_spike_tie_count += 1;
        }

        d_stats->recurrent_current_abs_sum += (double)sm.s_rec_abs_sum / ((double)sm.s_effective_steps * (double)H);
        d_stats->recurrent_pre_rate_sum += ((double)rec_pre_s * (double)inv_eff) / (double)H;
        d_stats->hidden_active_sum += (double)hid_pos_s / (double)H;
        d_stats->hidden_mean_sum += ((double)hid_cnt_s * (double)inv_eff) / (double)H;
        d_stats->raw_mean_sum += ((double)cand_cnt_s * (double)inv_eff) / (double)H;
        d_stats->input_rate_sum += ((double)in_sum_s * (double)inv_eff) / (double)D;

        double out_rate_all = 0.0;
        for (int c = 0; c < C; ++c) {
            double r = (double)sm.s_out_cnt[c] * (double)inv_eff;
            out_rate_all += r;
            d_stats->output_spikes[c] += r;
        }
        d_stats->output_rate_sum += out_rate_all / (double)C;
        if (out_rate_all == 0.0) d_stats->output_silent_sum += 1.0;

        float logits[SNN_MAX_C];
        float max_l = -1e30f;
        const float inv_temp = 1.0f / p.readout_temperature;
        for (int c = 0; c < C; ++c) {
            float sc = (float)(T - sm.s_first_steps[c]) + ((sm.s_prediction == c) ? 0.25f : 0.0f);
            float lg = sc * inv_temp;
            logits[c] = lg;
            if (lg > max_l) max_l = lg;
        }
        double sum_exp = 0.0;
        double exps[SNN_MAX_C];
        for (int c = 0; c < C; ++c) {
            double e = exp((double)(logits[c] - max_l));
            exps[c] = e;
            sum_exp += e;
        }
        d_stats->loss_sum += ((double)max_l + log(sum_exp) - (double)logits[target]);
        double max_p = 0.0, ent = 0.0;
        for (int c = 0; c < C; ++c) {
            double pr = exps[c] / sum_exp;
            if (pr > max_p) max_p = pr;
            ent -= pr * log(pr > 1e-12 ? pr : 1e-12);
        }
        d_stats->confidence_sum += max_p;
        d_stats->entropy_sum += ent;
    }
    __syncthreads();
}

struct ArmDeviceDesc {
    SNNParams params;
    float* W_in_T;
    float* W_rec_T;
    float* W_out;
    const float* base_b;
    const float* rec_l1_budget;
    float* rec_row_l1;
    const int32_t* shuffle;
    EpochStats* stats;
};

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void snn_online_epoch_multi_kernel(
    const ArmDeviceDesc* __restrict__ arms,
    const float* __restrict__ train_imgs,
    const int32_t* __restrict__ train_tgts,
    int32_t step_start,
    int32_t step_end
) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<SharedSampleMem<BLOCK_THREADS>*>(smem_raw);

    const ArmDeviceDesc arm = arms[blockIdx.x];
    const SNNParams p = arm.params;
    const int tid = threadIdx.x;

    if (step_start == 0) {
        for (int idx = tid; idx < (int)(sizeof(EpochStats) / sizeof(uint32_t)); idx += BLOCK_THREADS) {
            reinterpret_cast<uint32_t*>(arm.stats)[idx] = 0u;
        }
    }
    __syncthreads();

    const float reg_b = (tid < p.H) ? arm.base_b[tid] : 0.0f;
    int32_t reg_winner_cnt = 0;
    NeuronRegs<BLOCK_THREADS> nr;

    for (int32_t step = step_start; step < step_end; ++step) {
        int32_t s_idx = arm.shuffle[step];
        const float* img = train_imgs + (size_t)s_idx * p.D;
        int32_t tgt = train_tgts[s_idx];

        device_forward_sample<BLOCK_THREADS>(img, arm.W_in_T, arm.W_rec_T, arm.W_out, p, true, sm, nr);
        device_accumulate_online_stats<BLOCK_THREADS>(tgt, p, sm, nr, reg_winner_cnt, arm.stats);
        device_update_weights<BLOCK_THREADS>(
            arm.W_in_T, arm.W_rec_T, arm.W_out, arm.base_b, arm.rec_l1_budget, arm.rec_row_l1,
            tgt, p, sm, nr, reg_b, arm.stats
        );
        __syncthreads();
    }

    if (tid < p.H) {
        arm.stats->winners[tid] += (double)reg_winner_cnt;
    }
}

template <int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS) void snn_eval_batch_kernel(
    const float* __restrict__ W_in_T,
    const float* __restrict__ W_rec_T,
    const float* __restrict__ W_out,
    const float* __restrict__ imgs,
    const int32_t* __restrict__ tgts,
    int32_t n_samples,
    SNNParams p,
    int32_t want_trace,
    PerSampleEvalOut* __restrict__ d_out,
    uint32_t* __restrict__ d_winners,
    int32_t* __restrict__ d_preds,
    int32_t* __restrict__ d_dec_steps,
    int32_t* __restrict__ d_eff_steps,
    float* __restrict__ d_rec_cur,
    int32_t* __restrict__ d_nz_rec
) {
    extern __shared__ char smem_raw[];
    auto& sm = *reinterpret_cast<SharedSampleMem<BLOCK_THREADS>*>(smem_raw);
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    const int32_t sample_idx = blockIdx.x;
    if (sample_idx >= n_samples) return;
    const int tid = threadIdx.x;
    const int D = p.D;
    const int H = p.H;
    const int C = p.C;
    const int T = p.T;

    NeuronRegs<BLOCK_THREADS> nr;
    device_forward_sample<BLOCK_THREADS>(
        imgs + (size_t)sample_idx * D, W_in_T, W_rec_T, W_out, p, false, sm, nr
    );

    if (tid < H && nr.hidden_count > 0.0f) {
        atomicAdd(&d_winners[tid], 1u);
    }

    const float inv_eff = 1.0f / (float)sm.s_effective_steps;
    float rec_pre_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.rec_pre_sum : 0.0f, sm.s_warp);
    float hid_cnt_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.hidden_count : 0.0f, sm.s_warp);
    float cand_cnt_s = block_reduce_sum<NUM_WARPS>((tid < H) ? nr.candidate_count : 0.0f, sm.s_warp);
    float hid_pos_s = block_reduce_sum<NUM_WARPS>((tid < H && nr.hidden_count > 0.0f) ? 1.0f : 0.0f, sm.s_warp);

    float in_local = 0.0f;
    for (int i = tid; i < D; i += BLOCK_THREADS) in_local += sm.s_input_sum[i];
    float in_sum_s = block_reduce_sum<NUM_WARPS>(in_local, sm.s_warp);

    if (tid == 0) {
        int32_t target = tgts[sample_idx];
        float mean_rec_cur = sm.s_rec_abs_sum / ((float)sm.s_effective_steps * (float)H);
        if (want_trace >= 1) {
            d_preds[sample_idx] = sm.s_prediction;
        }
        if (want_trace >= 2) {
            d_dec_steps[sample_idx] = sm.s_decision_step;
            d_eff_steps[sample_idx] = sm.s_effective_steps;
            d_rec_cur[sample_idx] = mean_rec_cur;
            d_nz_rec[sample_idx] = sm.s_nonzero_rec_steps;
        }

        PerSampleEvalOut o;
        o.prediction = sm.s_prediction;
        o.decision_step = sm.s_decision_step;
        o.effective_steps = sm.s_effective_steps;
        o.nonzero_rec_steps = sm.s_nonzero_rec_steps;
        o.ties = sm.s_ties;
        o.exact_ties = sm.s_exact_ties;
        o.hid_pos_cnt = (int32_t)(hid_pos_s + 0.5f);
        o.pad0 = 0;
        o.mean_abs_rec_current = mean_rec_cur;
        o.rec_pre_rate = (rec_pre_s * inv_eff) / (float)H;
        o.input_rate = (in_sum_s * inv_eff) / (float)D;
        o.hidden_mean = (hid_cnt_s * inv_eff) / (float)H;
        o.raw_mean = (cand_cnt_s * inv_eff) / (float)H;

        float out_all = 0.0f;
        for (int c = 0; c < C; ++c) {
            float r = sm.s_out_cnt[c] * inv_eff;
            o.out_rates[c] = r;
            out_all += r;
        }
        o.output_rate = out_all / (float)C;

        float logits[SNN_MAX_C];
        float max_l = -1e30f;
        const float inv_temp = 1.0f / p.readout_temperature;
        for (int c = 0; c < C; ++c) {
            float sc = (float)(T - sm.s_first_steps[c]) + ((sm.s_prediction == c) ? 0.25f : 0.0f);
            float lg = sc * inv_temp;
            logits[c] = lg;
            if (lg > max_l) max_l = lg;
        }
        double sum_exp = 0.0;
        double exps[SNN_MAX_C];
        for (int c = 0; c < C; ++c) {
            double e = exp((double)(logits[c] - max_l));
            exps[c] = e;
            sum_exp += e;
        }
        o.loss = (float)((double)max_l + log(sum_exp) - (double)logits[target]);
        double max_p = 0.0, ent = 0.0;
        for (int c = 0; c < C; ++c) {
            double pr = exps[c] / sum_exp;
            if (pr > max_p) max_p = pr;
            ent -= pr * log(pr > 1e-12 ? pr : 1e-12);
        }
        o.confidence = (float)max_p;
        o.entropy = (float)ent;

        d_out[sample_idx] = o;
    }
}

__global__ void snn_reduce_eval_stats_kernel(
    const PerSampleEvalOut* __restrict__ d_out,
    const int32_t* __restrict__ tgts,
    const uint32_t* __restrict__ d_winners,
    int32_t n_samples,
    int32_t H,
    int32_t C,
    int32_t T,
    EpochStats* __restrict__ d_stats
) {
    __shared__ EpochStats s_part;
    const int tid = threadIdx.x;
    for (int idx = tid; idx < (int)(sizeof(EpochStats) / sizeof(uint32_t)); idx += blockDim.x) {
        reinterpret_cast<uint32_t*>(&s_part)[idx] = 0u;
    }
    __syncthreads();

    if (tid == 0) {
        s_part.total = n_samples;
        for (int32_t i = 0; i < n_samples; ++i) {
            const PerSampleEvalOut o = d_out[i];
            int32_t tgt = tgts[i];
            s_part.effective_step_sum += o.effective_steps;
            s_part.effective_step_histogram[o.effective_steps - 1] += 1;
            if (o.exact_ties) s_part.first_spike_exact_tie_count += 1;
            if (o.prediction >= 0) {
                s_part.decision_count += 1;
                s_part.timed_decision_count += 1;
                s_part.decision_step_sum += (o.decision_step + 1);
                s_part.decision_step_histogram[o.decision_step] += 1;
                s_part.class_decision_counts[o.prediction] += 1;
                if (o.prediction == tgt) s_part.correct += 1;
                if (o.ties) s_part.first_spike_tie_count += 1;
            }
            s_part.recurrent_current_abs_sum += (double)o.mean_abs_rec_current;
            s_part.recurrent_pre_rate_sum += (double)o.rec_pre_rate;
            s_part.hidden_active_sum += (double)o.hid_pos_cnt / (double)H;
            s_part.hidden_mean_sum += (double)o.hidden_mean;
            s_part.raw_mean_sum += (double)o.raw_mean;
            s_part.input_rate_sum += (double)o.input_rate;
            s_part.output_rate_sum += (double)o.output_rate;
            if (o.output_rate == 0.0f) s_part.output_silent_sum += 1.0;
            for (int c = 0; c < C; ++c) s_part.output_spikes[c] += (double)o.out_rates[c];
            s_part.loss_sum += (double)o.loss;
            s_part.confidence_sum += (double)o.confidence;
            s_part.entropy_sum += (double)o.entropy;
        }
    }
    __syncthreads();
    for (int h = tid; h < H; h += blockDim.x) {
        s_part.winners[h] = (double)d_winners[h];
    }
    __syncthreads();
    for (int idx = tid; idx < (int)(sizeof(EpochStats) / sizeof(uint32_t)); idx += blockDim.x) {
        reinterpret_cast<uint32_t*>(d_stats)[idx] = reinterpret_cast<const uint32_t*>(&s_part)[idx];
    }
}

static ArmDeviceDesc* g_d_descs = nullptr;
static ArmDeviceDesc* g_h_pin_descs = nullptr;

void ensure_runtime_init() {
    static bool configured = false;
    if (!configured) {
        int smem512 = (int)sizeof(SharedSampleMem<512>);
        int smem1024 = (int)sizeof(SharedSampleMem<1024>);
        if (smem512 > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(
                snn_online_epoch_multi_kernel<512>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem512));
            CUDA_CHECK(cudaFuncSetAttribute(
                snn_eval_batch_kernel<512>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem512));
        }
        if (smem1024 > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(
                snn_online_epoch_multi_kernel<1024>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem1024));
            CUDA_CHECK(cudaFuncSetAttribute(
                snn_eval_batch_kernel<1024>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem1024));
        }
        CUDA_CHECK(cudaMalloc(&g_d_descs, sizeof(ArmDeviceDesc) * SNN_MAX_MULTI_ARMS));
        CUDA_CHECK(cudaMallocHost(&g_h_pin_descs, sizeof(ArmDeviceDesc) * SNN_MAX_MULTI_ARMS));
        configured = true;
    }
}

}  // namespace

extern "C" {

SNNCudaDataset* snn_cuda_upload_datasets(
    int32_t D,
    int32_t P_train,
    const float* train_imgs,
    const int32_t* train_tgts,
    int32_t P_test,
    const float* test_imgs,
    const int32_t* test_tgts,
    const float* noisy15_imgs,
    const float* occ_imgs
) {
    ensure_runtime_init();
    auto* ds = new SNNCudaDataset();
    ds->D = D;
    ds->P_train = P_train;
    ds->P_test = P_test;

    CUDA_CHECK(cudaMalloc(&ds->d_train_imgs, sizeof(float) * (size_t)P_train * D));
    CUDA_CHECK(cudaMalloc(&ds->d_train_tgts, sizeof(int32_t) * (size_t)P_train));
    CUDA_CHECK(cudaMalloc(&ds->d_test_imgs, sizeof(float) * (size_t)P_test * D));
    CUDA_CHECK(cudaMalloc(&ds->d_test_tgts, sizeof(int32_t) * (size_t)P_test));
    CUDA_CHECK(cudaMalloc(&ds->d_noisy15_imgs, sizeof(float) * (size_t)P_train * D));
    CUDA_CHECK(cudaMalloc(&ds->d_occ_imgs, sizeof(float) * (size_t)P_train * D));

    CUDA_CHECK(cudaMemcpy(ds->d_train_imgs, train_imgs, sizeof(float) * (size_t)P_train * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds->d_train_tgts, train_tgts, sizeof(int32_t) * (size_t)P_train, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds->d_test_imgs, test_imgs, sizeof(float) * (size_t)P_test * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds->d_test_tgts, test_tgts, sizeof(int32_t) * (size_t)P_test, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds->d_noisy15_imgs, noisy15_imgs, sizeof(float) * (size_t)P_train * D, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ds->d_occ_imgs, occ_imgs, sizeof(float) * (size_t)P_train * D, cudaMemcpyHostToDevice));
    return ds;
}

void snn_cuda_free_datasets(SNNCudaDataset* ds) {
    if (!ds) return;
    cudaFree(ds->d_train_imgs);
    cudaFree(ds->d_train_tgts);
    cudaFree(ds->d_test_imgs);
    cudaFree(ds->d_test_tgts);
    cudaFree(ds->d_noisy15_imgs);
    cudaFree(ds->d_occ_imgs);
    delete ds;
}

SNNCudaArm* snn_cuda_create_arm(
    const SNNParams* params,
    const float* W_in_T,
    const float* W_rec_T,
    const float* W_out,
    const float* base_b,
    const float* rec_l1_budget,
    const float* rec_row_l1,
    int32_t max_train_samples,
    int32_t max_eval_samples
) {
    ensure_runtime_init();
    auto* arm = new SNNCudaArm();
    arm->params = *params;
    arm->max_eval_samples = max_eval_samples;
    CUDA_CHECK(cudaStreamCreateWithFlags(&arm->stream, cudaStreamNonBlocking));

    const size_t sz_win = sizeof(float) * (size_t)params->D * params->H_pad;
    const size_t sz_wrec = sizeof(float) * (size_t)params->H * params->H_pad;
    const size_t sz_wout = sizeof(float) * (size_t)params->C * params->H_pad;
    const size_t sz_vec = sizeof(float) * (size_t)params->H_pad;

    CUDA_CHECK(cudaMalloc(&arm->d_W_in_T, sz_win));
    CUDA_CHECK(cudaMalloc(&arm->d_W_rec_T, sz_wrec));
    CUDA_CHECK(cudaMalloc(&arm->d_W_out, sz_wout));
    CUDA_CHECK(cudaMalloc(&arm->d_base_b, sz_vec));
    CUDA_CHECK(cudaMalloc(&arm->d_rec_l1_budget, sz_vec));
    CUDA_CHECK(cudaMalloc(&arm->d_rec_row_l1, sz_vec));

    CUDA_CHECK(cudaMemcpy(arm->d_W_in_T, W_in_T, sz_win, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arm->d_W_rec_T, W_rec_T, sz_wrec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arm->d_W_out, W_out, sz_wout, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arm->d_base_b, base_b, sz_vec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arm->d_rec_l1_budget, rec_l1_budget, sz_vec, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(arm->d_rec_row_l1, rec_row_l1, sz_vec, cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMalloc(&arm->d_shuffle, sizeof(int32_t) * (size_t)max_train_samples));
    CUDA_CHECK(cudaMalloc(&arm->d_online_stats, sizeof(EpochStats)));
    CUDA_CHECK(cudaMalloc(&arm->d_eval_samples, sizeof(PerSampleEvalOut) * (size_t)max_eval_samples));
    CUDA_CHECK(cudaMalloc(&arm->d_eval_winners, sizeof(uint32_t) * SNN_MAX_H));

    CUDA_CHECK(cudaMallocHost(&arm->h_pin_W_in_T, sz_win));
    CUDA_CHECK(cudaMallocHost(&arm->h_pin_W_rec_T, sz_wrec));
    CUDA_CHECK(cudaMallocHost(&arm->h_pin_W_out, sz_wout));
    CUDA_CHECK(cudaMallocHost(&arm->h_pin_shuffle, sizeof(int32_t) * (size_t)max_train_samples));
    CUDA_CHECK(cudaMallocHost(&arm->h_pin_online_stats, sizeof(EpochStats)));

    for (int s = 0; s < SNN_MAX_EVAL_SLOTS; ++s) {
        // Slots 0,1 need full trace up to max_train_samples; Slot 2 is test (no trace); Slots 3..8 need preds up to max_train_samples
        size_t tr_n = (s <= 1) ? (size_t)max_eval_samples : (size_t)max_train_samples;
        CUDA_CHECK(cudaMalloc(&arm->d_slot_stats[s], sizeof(EpochStats)));
        CUDA_CHECK(cudaMalloc(&arm->d_slot_preds[s], sizeof(int32_t) * tr_n));
        CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_stats[s], sizeof(EpochStats)));
        CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_preds[s], sizeof(int32_t) * tr_n));
        if (s <= 1) {
            CUDA_CHECK(cudaMalloc(&arm->d_slot_dec_steps[s], sizeof(int32_t) * tr_n));
            CUDA_CHECK(cudaMalloc(&arm->d_slot_eff_steps[s], sizeof(int32_t) * tr_n));
            CUDA_CHECK(cudaMalloc(&arm->d_slot_rec_cur[s], sizeof(float) * tr_n));
            CUDA_CHECK(cudaMalloc(&arm->d_slot_nz_rec[s], sizeof(int32_t) * tr_n));
            CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_dec_steps[s], sizeof(int32_t) * tr_n));
            CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_eff_steps[s], sizeof(int32_t) * tr_n));
            CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_rec_cur[s], sizeof(float) * tr_n));
            CUDA_CHECK(cudaMallocHost(&arm->h_pin_slot_nz_rec[s], sizeof(int32_t) * tr_n));
        } else {
            arm->d_slot_dec_steps[s] = nullptr;
            arm->d_slot_eff_steps[s] = nullptr;
            arm->d_slot_rec_cur[s] = nullptr;
            arm->d_slot_nz_rec[s] = nullptr;
            arm->h_pin_slot_dec_steps[s] = nullptr;
            arm->h_pin_slot_eff_steps[s] = nullptr;
            arm->h_pin_slot_rec_cur[s] = nullptr;
            arm->h_pin_slot_nz_rec[s] = nullptr;
        }
    }
    return arm;
}

void snn_cuda_free_arm(SNNCudaArm* arm) {
    if (!arm) return;
    cudaStreamSynchronize(arm->stream);
    cudaFree(arm->d_W_in_T);
    cudaFree(arm->d_W_rec_T);
    cudaFree(arm->d_W_out);
    cudaFree(arm->d_base_b);
    cudaFree(arm->d_rec_l1_budget);
    cudaFree(arm->d_rec_row_l1);
    cudaFree(arm->d_shuffle);
    cudaFree(arm->d_online_stats);
    cudaFree(arm->d_eval_samples);
    cudaFree(arm->d_eval_winners);

    cudaFreeHost(arm->h_pin_W_in_T);
    cudaFreeHost(arm->h_pin_W_rec_T);
    cudaFreeHost(arm->h_pin_W_out);
    cudaFreeHost(arm->h_pin_shuffle);
    cudaFreeHost(arm->h_pin_online_stats);

    for (int s = 0; s < SNN_MAX_EVAL_SLOTS; ++s) {
        cudaFree(arm->d_slot_stats[s]);
        cudaFree(arm->d_slot_preds[s]);
        cudaFreeHost(arm->h_pin_slot_stats[s]);
        cudaFreeHost(arm->h_pin_slot_preds[s]);
        if (s <= 1) {
            cudaFree(arm->d_slot_dec_steps[s]);
            cudaFree(arm->d_slot_eff_steps[s]);
            cudaFree(arm->d_slot_rec_cur[s]);
            cudaFree(arm->d_slot_nz_rec[s]);
            cudaFreeHost(arm->h_pin_slot_dec_steps[s]);
            cudaFreeHost(arm->h_pin_slot_eff_steps[s]);
            cudaFreeHost(arm->h_pin_slot_rec_cur[s]);
            cudaFreeHost(arm->h_pin_slot_nz_rec[s]);
        }
    }

    cudaStreamDestroy(arm->stream);
    delete arm;
}

void snn_cuda_train_epoch_multi(
    SNNCudaArm** arms,
    int32_t num_arms,
    const SNNCudaDataset* ds,
    const int32_t* const* shuffle_per_arm,
    EpochStats* out_stats_per_arm
) {
    if (num_arms <= 0 || num_arms > SNN_MAX_MULTI_ARMS) return;
    const int32_t P = ds->P_train;
    cudaStream_t launch_stream = arms[0]->stream;
    int max_H = 0;

    for (int a = 0; a < num_arms; ++a) {
        if (arms[a]->params.H > max_H) max_H = arms[a]->params.H;
        memcpy(arms[a]->h_pin_shuffle, shuffle_per_arm[a], sizeof(int32_t) * (size_t)P);
        CUDA_CHECK(cudaMemcpyAsync(
            arms[a]->d_shuffle, arms[a]->h_pin_shuffle, sizeof(int32_t) * (size_t)P,
            cudaMemcpyHostToDevice, launch_stream
        ));

        g_h_pin_descs[a].params = arms[a]->params;
        g_h_pin_descs[a].W_in_T = arms[a]->d_W_in_T;
        g_h_pin_descs[a].W_rec_T = arms[a]->d_W_rec_T;
        g_h_pin_descs[a].W_out = arms[a]->d_W_out;
        g_h_pin_descs[a].base_b = arms[a]->d_base_b;
        g_h_pin_descs[a].rec_l1_budget = arms[a]->d_rec_l1_budget;
        g_h_pin_descs[a].rec_row_l1 = arms[a]->d_rec_row_l1;
        g_h_pin_descs[a].shuffle = arms[a]->d_shuffle;
        g_h_pin_descs[a].stats = arms[a]->d_online_stats;
    }

    CUDA_CHECK(cudaMemcpyAsync(
        g_d_descs, g_h_pin_descs, sizeof(ArmDeviceDesc) * (size_t)num_arms,
        cudaMemcpyHostToDevice, launch_stream
    ));

    const int32_t chunk_steps = (max_H <= 512) ? 1500 : 600;
    for (int32_t s0 = 0; s0 < P; s0 += chunk_steps) {
        int32_t s1 = (s0 + chunk_steps < P) ? (s0 + chunk_steps) : P;
        if (max_H <= 512) {
            snn_online_epoch_multi_kernel<512><<<num_arms, 512, sizeof(SharedSampleMem<512>), launch_stream>>>(
                g_d_descs, ds->d_train_imgs, ds->d_train_tgts, s0, s1
            );
        } else {
            snn_online_epoch_multi_kernel<1024><<<num_arms, 1024, sizeof(SharedSampleMem<1024>), launch_stream>>>(
                g_d_descs, ds->d_train_imgs, ds->d_train_tgts, s0, s1
            );
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(launch_stream));
    }

    for (int a = 0; a < num_arms; ++a) {
        CUDA_CHECK(cudaMemcpyAsync(
            arms[a]->h_pin_online_stats, arms[a]->d_online_stats, sizeof(EpochStats),
            cudaMemcpyDeviceToHost, launch_stream
        ));
    }
    CUDA_CHECK(cudaStreamSynchronize(launch_stream));
    for (int a = 0; a < num_arms; ++a) {
        out_stats_per_arm[a] = *(arms[a]->h_pin_online_stats);
    }
}

void snn_cuda_upload_weights_async(
    SNNCudaArm* arm,
    const float* W_in_T,
    const float* W_rec_T,
    const float* W_out
) {
    const size_t sz_win = sizeof(float) * (size_t)arm->params.D * arm->params.H_pad;
    const size_t sz_wrec = sizeof(float) * (size_t)arm->params.H * arm->params.H_pad;
    const size_t sz_wout = sizeof(float) * (size_t)arm->params.C * arm->params.H_pad;

    memcpy(arm->h_pin_W_in_T, W_in_T, sz_win);
    memcpy(arm->h_pin_W_rec_T, W_rec_T, sz_wrec);
    memcpy(arm->h_pin_W_out, W_out, sz_wout);

    CUDA_CHECK(cudaMemcpyAsync(arm->d_W_in_T, arm->h_pin_W_in_T, sz_win, cudaMemcpyHostToDevice, arm->stream));
    CUDA_CHECK(cudaMemcpyAsync(arm->d_W_rec_T, arm->h_pin_W_rec_T, sz_wrec, cudaMemcpyHostToDevice, arm->stream));
    CUDA_CHECK(cudaMemcpyAsync(arm->d_W_out, arm->h_pin_W_out, sz_wout, cudaMemcpyHostToDevice, arm->stream));
}

void snn_cuda_download_weights(
    SNNCudaArm* arm,
    float* W_in_T,
    float* W_rec_T,
    float* W_out,
    float* rec_row_l1
) {
    const size_t sz_win = sizeof(float) * (size_t)arm->params.D * arm->params.H_pad;
    const size_t sz_wrec = sizeof(float) * (size_t)arm->params.H * arm->params.H_pad;
    const size_t sz_wout = sizeof(float) * (size_t)arm->params.C * arm->params.H_pad;
    const size_t sz_vec = sizeof(float) * (size_t)arm->params.H_pad;

    CUDA_CHECK(cudaMemcpyAsync(W_in_T, arm->d_W_in_T, sz_win, cudaMemcpyDeviceToHost, arm->stream));
    CUDA_CHECK(cudaMemcpyAsync(W_rec_T, arm->d_W_rec_T, sz_wrec, cudaMemcpyDeviceToHost, arm->stream));
    CUDA_CHECK(cudaMemcpyAsync(W_out, arm->d_W_out, sz_wout, cudaMemcpyDeviceToHost, arm->stream));
    if (rec_row_l1) {
        CUDA_CHECK(cudaMemcpyAsync(rec_row_l1, arm->d_rec_row_l1, sz_vec, cudaMemcpyDeviceToHost, arm->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(arm->stream));
}

// Queue an evaluation pass into `slot_id` (0..9) on `arm->stream`.
// want_trace: 0 = stats only, 1 = stats + predictions, 2 = stats + full 5-array counterfactual trace (slots 0,1)
void snn_cuda_queue_eval_slot(
    SNNCudaArm* arm,
    const SNNCudaDataset* ds,
    int32_t slot_id,
    int32_t dataset_kind,
    int32_t rec_enabled_override,
    int32_t max_hops_override,
    int32_t want_trace,
    int32_t want_stats
) {
    const float* d_imgs = nullptr;
    const int32_t* d_tgts = nullptr;
    int32_t N = 0;
    if (dataset_kind == 0) {
        d_imgs = ds->d_train_imgs; d_tgts = ds->d_train_tgts; N = ds->P_train;
    } else if (dataset_kind == 1) {
        d_imgs = ds->d_test_imgs; d_tgts = ds->d_test_tgts; N = ds->P_test;
    } else if (dataset_kind == 2) {
        d_imgs = ds->d_noisy15_imgs; d_tgts = ds->d_train_tgts; N = ds->P_train;
    } else {
        d_imgs = ds->d_occ_imgs; d_tgts = ds->d_train_tgts; N = ds->P_train;
    }

    SNNParams p = arm->params;
    p.recurrent_forward_enabled = rec_enabled_override;
    p.max_recurrent_hops = max_hops_override;

    if (want_stats) {
        CUDA_CHECK(cudaMemsetAsync(arm->d_eval_winners, 0, sizeof(uint32_t) * SNN_MAX_H, arm->stream));
    }

    if (p.H <= 512) {
        snn_eval_batch_kernel<512><<<N, 512, sizeof(SharedSampleMem<512>), arm->stream>>>(
            arm->d_W_in_T, arm->d_W_rec_T, arm->d_W_out,
            d_imgs, d_tgts, N, p, want_trace,
            arm->d_eval_samples, arm->d_eval_winners,
            arm->d_slot_preds[slot_id], arm->d_slot_dec_steps[slot_id], arm->d_slot_eff_steps[slot_id],
            arm->d_slot_rec_cur[slot_id], arm->d_slot_nz_rec[slot_id]
        );
    } else {
        snn_eval_batch_kernel<1024><<<N, 1024, sizeof(SharedSampleMem<1024>), arm->stream>>>(
            arm->d_W_in_T, arm->d_W_rec_T, arm->d_W_out,
            d_imgs, d_tgts, N, p, want_trace,
            arm->d_eval_samples, arm->d_eval_winners,
            arm->d_slot_preds[slot_id], arm->d_slot_dec_steps[slot_id], arm->d_slot_eff_steps[slot_id],
            arm->d_slot_rec_cur[slot_id], arm->d_slot_nz_rec[slot_id]
        );
    }
    CUDA_CHECK(cudaGetLastError());

    if (want_stats) {
        snn_reduce_eval_stats_kernel<<<1, 256, 0, arm->stream>>>(
            arm->d_eval_samples, d_tgts, arm->d_eval_winners, N, p.H, p.C, p.T, arm->d_slot_stats[slot_id]
        );
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_stats[slot_id], arm->d_slot_stats[slot_id], sizeof(EpochStats),
            cudaMemcpyDeviceToHost, arm->stream
        ));
    }

    if (want_trace >= 1) {
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_preds[slot_id], arm->d_slot_preds[slot_id], sizeof(int32_t) * (size_t)N,
            cudaMemcpyDeviceToHost, arm->stream
        ));
    }
    if (want_trace >= 2) {
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_dec_steps[slot_id], arm->d_slot_dec_steps[slot_id], sizeof(int32_t) * (size_t)N,
            cudaMemcpyDeviceToHost, arm->stream
        ));
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_eff_steps[slot_id], arm->d_slot_eff_steps[slot_id], sizeof(int32_t) * (size_t)N,
            cudaMemcpyDeviceToHost, arm->stream
        ));
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_rec_cur[slot_id], arm->d_slot_rec_cur[slot_id], sizeof(float) * (size_t)N,
            cudaMemcpyDeviceToHost, arm->stream
        ));
        CUDA_CHECK(cudaMemcpyAsync(
            arm->h_pin_slot_nz_rec[slot_id], arm->d_slot_nz_rec[slot_id], sizeof(int32_t) * (size_t)N,
            cudaMemcpyDeviceToHost, arm->stream
        ));
    }
}

void snn_cuda_read_eval_slot(
    SNNCudaArm* arm,
    int32_t slot_id,
    int32_t n_samples,
    int32_t want_trace,
    int32_t want_stats,
    int32_t do_sync,
    EpochStats* out_stats,
    int32_t* out_preds,
    int32_t* out_dec_steps,
    int32_t* out_eff_steps,
    float* out_rec_cur,
    int32_t* out_nz_rec
) {
    if (do_sync) {
        CUDA_CHECK(cudaStreamSynchronize(arm->stream));
    }
    if (want_stats && out_stats) {
        *out_stats = *(arm->h_pin_slot_stats[slot_id]);
    }
    if (want_trace >= 1 && out_preds) {
        memcpy(out_preds, arm->h_pin_slot_preds[slot_id], sizeof(int32_t) * (size_t)n_samples);
    }
    if (want_trace >= 2) {
        if (out_dec_steps) memcpy(out_dec_steps, arm->h_pin_slot_dec_steps[slot_id], sizeof(int32_t) * (size_t)n_samples);
        if (out_eff_steps) memcpy(out_eff_steps, arm->h_pin_slot_eff_steps[slot_id], sizeof(int32_t) * (size_t)n_samples);
        if (out_rec_cur) memcpy(out_rec_cur, arm->h_pin_slot_rec_cur[slot_id], sizeof(float) * (size_t)n_samples);
        if (out_nz_rec) memcpy(out_nz_rec, arm->h_pin_slot_nz_rec[slot_id], sizeof(int32_t) * (size_t)n_samples);
    }
}

void snn_cuda_sync_arm(SNNCudaArm* arm) {
    CUDA_CHECK(cudaStreamSynchronize(arm->stream));
}

}  // extern "C"
