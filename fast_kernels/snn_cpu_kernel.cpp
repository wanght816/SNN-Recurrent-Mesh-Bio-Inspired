#include "snn_common.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline void zero_epoch_stats(EpochStats* st) {
    std::memset(st, 0, sizeof(EpochStats));
}

inline void merge_epoch_stats(EpochStats* dst, const EpochStats& src, int H, int T) {
    dst->total += src.total;
    dst->correct += src.correct;
    dst->decision_count += src.decision_count;
    dst->timed_decision_count += src.timed_decision_count;
    dst->decision_step_sum += src.decision_step_sum;
    dst->effective_step_sum += src.effective_step_sum;
    dst->first_spike_tie_count += src.first_spike_tie_count;
    dst->first_spike_exact_tie_count += src.first_spike_exact_tie_count;

    for (int t = 0; t < T; ++t) {
        dst->effective_step_histogram[t] += src.effective_step_histogram[t];
        dst->decision_step_histogram[t] += src.decision_step_histogram[t];
    }
    for (int c = 0; c < SNN_MAX_C; ++c) {
        dst->class_decision_counts[c] += src.class_decision_counts[c];
        dst->output_spikes[c] += src.output_spikes[c];
    }
    dst->successful_output_update_calls += src.successful_output_update_calls;
    dst->active_row_update_events += src.active_row_update_events;
    dst->target_correction_samples += src.target_correction_samples;

    dst->recurrent_current_abs_sum += src.recurrent_current_abs_sum;
    dst->recurrent_pre_rate_sum += src.recurrent_pre_rate_sum;
    dst->loss_sum += src.loss_sum;
    dst->confidence_sum += src.confidence_sum;
    dst->entropy_sum += src.entropy_sum;
    dst->input_rate_sum += src.input_rate_sum;
    dst->output_rate_sum += src.output_rate_sum;
    dst->output_silent_sum += src.output_silent_sum;
    dst->hidden_active_sum += src.hidden_active_sum;
    dst->hidden_mean_sum += src.hidden_mean_sum;
    dst->raw_mean_sum += src.raw_mean_sum;

    for (int h = 0; h < H; ++h) {
        dst->winners[h] += src.winners[h];
    }
}

struct SampleWorkspace {
    alignas(64) float drive[SNN_MAX_D];
    alignas(64) float phase[SNN_MAX_D];
    alignas(64) float ff_vesicle[SNN_MAX_D];
    alignas(64) float input_sum[SNN_MAX_D];
    int32_t nz_drive_idx[SNN_MAX_D];
    int32_t nz_spike_idx[SNN_MAX_D];
    float nz_spike_val[SNN_MAX_D];

    alignas(64) float hidden_membrane[SNN_MAX_H_PAD];
    alignas(64) float current_ff[SNN_MAX_H_PAD];
    alignas(64) float rec_current[SNN_MAX_H_PAD];
    alignas(64) float voltage[SNN_MAX_H_PAD];
    alignas(64) float last_rec_v[SNN_MAX_H_PAD];
    alignas(64) float adapt_thresh[SNN_MAX_H_PAD];
    alignas(64) float pre_trace[SNN_MAX_H_PAD];
    alignas(64) float eligibility_at_dec[SNN_MAX_H_PAD];
    alignas(64) float eligibility[SNN_MAX_H_PAD];
    alignas(64) float hidden_count[SNN_MAX_H_PAD];
    alignas(64) float candidate_count[SNN_MAX_H_PAD];
    alignas(64) float rec_pre_sum[SNN_MAX_H_PAD];
    int32_t can_fire_at[SNN_MAX_H_PAD];

    // Sparse spike history per step for plasticity
    int32_t step_spike_idx[SNN_MAX_T][SNN_MAX_H];
    int32_t step_spike_cnt[SNN_MAX_T];
    alignas(64) float post_spikes[SNN_MAX_T][SNN_MAX_H_PAD];

    // Output state
    float output_membrane[SNN_MAX_C];
    float out_syn_current[SNN_MAX_C];
    float output_count[SNN_MAX_C];
    int32_t first_steps[SNN_MAX_C];
    float decision_voltages[SNN_MAX_C];

    int32_t prediction;
    int32_t decision_step;
    int32_t effective_steps;
    int32_t simulated_steps;
    int32_t nonzero_rec_steps;
    float rec_current_abs_sum;
    bool ties;
    bool exact_ties;
    float decision_rival_gap;
    int32_t decision_rival_idx;
    float decision_rival_v;
};

// AVX2 helper: dst[0..H_pad-1] += scale * src[0..H_pad-1]
inline void avx2_fmadd_vec(float* __restrict__ dst, const float* __restrict__ src, float scale, int H_pad) {
    __m256 vscale = _mm256_set1_ps(scale);
    for (int h = 0; h < H_pad; h += 8) {
        __m256 vd = _mm256_load_ps(dst + h);
        __m256 vs = _mm256_load_ps(src + h);
        _mm256_store_ps(dst + h, _mm256_fmadd_ps(vscale, vs, vd));
    }
}

// AVX2 helper: dst[0..H_pad-1] += src[0..H_pad-1] (when spike == 1.0f)
inline void avx2_add_vec(float* __restrict__ dst, const float* __restrict__ src, int H_pad) {
    for (int h = 0; h < H_pad; h += 8) {
        __m256 vd = _mm256_load_ps(dst + h);
        __m256 vs = _mm256_load_ps(src + h);
        _mm256_store_ps(dst + h, _mm256_add_ps(vd, vs));
    }
}

inline void avx2_scale_vec(float* __restrict__ dst, float scale, int H_pad) {
    __m256 vscale = _mm256_set1_ps(scale);
    for (int h = 0; h < H_pad; h += 8) {
        _mm256_store_ps(dst + h, _mm256_mul_ps(_mm256_load_ps(dst + h), vscale));
    }
}

void forward_single_sample(
    const float* __restrict__ img,
    const float* __restrict__ W_in_T,
    const float* __restrict__ W_rec_T,
    const float* __restrict__ W_out,
    const SNNParams& p,
    bool training,
    SampleWorkspace& ws
) {
    const int D = p.D;
    const int H = p.H;
    const int H_pad = p.H_pad;
    const int C = p.C;
    const int T = p.T;
    const int k = p.k;
    const int enc = training ? p.encoding_mode : p.eval_encoding_mode;

    int n_nz_drive = 0;
    for (int i = 0; i < D; ++i) {
        float v = img[i] * p.input_scale;
        if (enc != 1) {
            v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
        }
        ws.drive[i] = v;
        ws.phase[i] = 0.0f;
        ws.input_sum[i] = 0.0f;
        if (p.ff_std_drop > 0.0f) {
            ws.ff_vesicle[i] = 1.0f;
        }
        if (v > 0.0f) {
            ws.nz_drive_idx[n_nz_drive++] = i;
        }
    }

    std::memset(ws.hidden_membrane, 0, sizeof(float) * H_pad);
    if (p.post_onset_hops > 0) {
        std::memset(ws.last_rec_v, 0, sizeof(float) * H_pad);
    }
    std::memset(ws.pre_trace, 0, sizeof(float) * H_pad);
    std::memset(ws.eligibility_at_dec, 0, sizeof(float) * H_pad);
    std::memset(ws.hidden_count, 0, sizeof(float) * H_pad);
    std::memset(ws.candidate_count, 0, sizeof(float) * H_pad);
    std::memset(ws.rec_pre_sum, 0, sizeof(float) * H_pad);
    if (p.hidden_refractory_steps > 0) {
        std::memset(ws.can_fire_at, 0, sizeof(int32_t) * H_pad);
    }
    if (p.hidden_adapt_jump > 0.0f) {
        std::memset(ws.adapt_thresh, 0, sizeof(float) * H_pad);
    }
    for (int c = 0; c < C; ++c) {
        ws.output_membrane[c] = 0.0f;
        ws.out_syn_current[c] = 0.0f;
        ws.output_count[c] = 0.0f;
        ws.first_steps[c] = T;
        ws.decision_voltages[c] = 0.0f;
    }

    ws.prediction = -1;
    ws.decision_step = T;
    ws.effective_steps = 0;
    ws.simulated_steps = 0;
    ws.nonzero_rec_steps = 0;
    ws.rec_current_abs_sum = 0.0f;
    ws.ties = false;
    ws.exact_ties = false;
    ws.decision_rival_gap = 0.0f;
    ws.decision_rival_idx = 0;
    ws.decision_rival_v = 0.0f;

    float urgency_decay = 1.0f;
    float conflict_decay = 1.0f;
    int rec_hops_used = 0;
    int onset_t = -1;
    bool pre_seen = false;
    const bool btsp_track = (p.post_onset_hops > 0) && (p.rec_err_apical > 0.0f);
    const bool track_rival = (p.rpe_rival_tau > 0.0f) || (p.out_rival_ltd > 0.0f) ||
                             (p.out_d2_surround > 0.0f) || (p.rec_surprise_boost > 0.0f) || btsp_track;
    const bool track_rival1 = (p.out_rival_ltd > 0.0f) || (p.out_d2_surround > 0.0f) || btsp_track;
    const float inv_hidden_div = 1.0f / p.hidden_divisor;
    const float inv_rec_div = 1.0f / p.recurrent_divisor;
    const float inv_out_div = 1.0f / p.output_divisor;
    const int in_only_start = p.use_port ? (H - 2 * p.n_spec) : H;
    const int out_only_start = p.use_port ? (H - p.n_spec) : H;

    int prev_spike_cnt = 0;

    for (int t = 0; t < T; ++t) {
        ws.effective_steps += 1;

        // 1. Input encoding & sparse active input spike list
        int n_in_spikes = 0;
        const bool unit_ff_spikes = (enc == 0 && p.ff_std_drop <= 0.0f);
        if (enc == 0) {
            for (int idx = 0; idx < n_nz_drive; ++idx) {
                int i = ws.nz_drive_idx[idx];
                float adv = ws.phase[i] + ws.drive[i];
                if (adv >= 1.0f) {
                    ws.phase[i] = adv - 1.0f;
                    float drv_sp = 1.0f;
                    if (p.ff_std_drop > 0.0f) {
                        float fv = ws.ff_vesicle[i];
                        drv_sp = fv;
                        ws.ff_vesicle[i] = fv - p.ff_std_drop * (fv - p.ff_std_floor);
                    }
                    ws.input_sum[i] += drv_sp;
                    ws.nz_spike_idx[n_in_spikes] = i;
                    ws.nz_spike_val[n_in_spikes] = drv_sp;
                    n_in_spikes++;
                } else {
                    ws.phase[i] = adv;
                }
            }
        } else {
            for (int idx = 0; idx < n_nz_drive; ++idx) {
                int i = ws.nz_drive_idx[idx];
                float sp = ws.drive[i];
                float drv_sp = sp;
                if (p.ff_std_drop > 0.0f) {
                    float fv = ws.ff_vesicle[i];
                    drv_sp = sp * fv;
                    ws.ff_vesicle[i] = fv - p.ff_std_drop * (fv - p.ff_std_floor) * sp;
                }
                ws.input_sum[i] += drv_sp;
                ws.nz_spike_idx[n_in_spikes] = i;
                ws.nz_spike_val[n_in_spikes] = drv_sp;
                n_in_spikes++;
            }
        }

        // 2. Recurrent pre-spikes & sparse recurrent current
        for (int s = 0; s < prev_spike_cnt; ++s) {
            ws.rec_pre_sum[ws.step_spike_idx[t - 1][s]] += 1.0f;
        }

        bool compute_rec = p.recurrent_forward_enabled && (prev_spike_cnt > 0);
        if (p.max_recurrent_hops > 0 && rec_hops_used >= p.max_recurrent_hops) {
            compute_rec = false;
        }

        if (compute_rec) {
            std::memset(ws.rec_current, 0, sizeof(float) * H_pad);
            const int32_t* prev_idx = ws.step_spike_idx[t - 1];
            for (int s = 0; s < prev_spike_cnt; ++s) {
                avx2_add_vec(ws.rec_current, W_rec_T + (size_t)prev_idx[s] * H_pad, H_pad);
            }
            avx2_scale_vec(ws.rec_current, inv_rec_div, H_pad);
            if (p.rec_lateral_inh > 0.0f) {
                if (p.use_port && p.post_onset_hops > 0) {
                    float pos_sum1 = 0.0f, pos_sum2 = 0.0f;
                    for (int h = 0; h < out_only_start; ++h) {
                        if (ws.rec_current[h] > 0.0f) pos_sum1 += ws.rec_current[h];
                    }
                    for (int h = out_only_start; h < H; ++h) {
                        if (ws.rec_current[h] > 0.0f) pos_sum2 += ws.rec_current[h];
                    }
                    float inh1 = p.rec_lateral_inh * (pos_sum1 / (float)std::max(1, out_only_start));
                    float inh2 = p.rec_lateral_inh * (pos_sum2 / (float)std::max(1, H - out_only_start));
                    for (int h = 0; h < out_only_start; ++h) ws.rec_current[h] -= inh1;
                    for (int h = out_only_start; h < H; ++h) ws.rec_current[h] -= inh2;
                } else {
                    float pos_sum = 0.0f;
                    for (int h = 0; h < H; ++h) {
                        if (ws.rec_current[h] > 0.0f) pos_sum += ws.rec_current[h];
                    }
                    float inh = p.rec_lateral_inh * (pos_sum / (float)H);
                    __m256 vinh = _mm256_set1_ps(inh);
                    for (int h = 0; h < H_pad; h += 8) {
                        _mm256_store_ps(ws.rec_current + h, _mm256_sub_ps(_mm256_load_ps(ws.rec_current + h), vinh));
                    }
                }
            }
        }

        // 3. Sparse feedforward current
        std::memset(ws.current_ff, 0, sizeof(float) * H_pad);
        if (unit_ff_spikes) {
            for (int s = 0; s < n_in_spikes; ++s) {
                avx2_add_vec(ws.current_ff, W_in_T + (size_t)ws.nz_spike_idx[s] * H_pad, H_pad);
            }
        } else {
            for (int s = 0; s < n_in_spikes; ++s) {
                avx2_fmadd_vec(ws.current_ff, W_in_T + (size_t)ws.nz_spike_idx[s] * H_pad, ws.nz_spike_val[s], H_pad);
            }
        }
        avx2_scale_vec(ws.current_ff, inv_hidden_div, H_pad);

        // 4. Apical dendritic coincidence gain & recurrent L1 accounting
        if (compute_rec) {
            if (p.rec_apical_gain > 0.0f) {
                const float inv_sat = (p.rec_apical_sat > 0.0f) ? (1.0f / p.rec_apical_sat) : 0.0f;
                for (int h = 0; h < out_only_start; ++h) {
                    float basal = ws.hidden_membrane[h] * p.hidden_decay + ws.current_ff[h];
                    if (basal < 0.0f) basal = 0.0f;
                    if (p.rec_apical_sat > 0.0f) {
                        basal = std::tanh(basal * inv_sat) * p.rec_apical_sat;
                    }
                    ws.rec_current[h] *= (1.0f + p.rec_apical_gain * basal);
                }
                if (p.use_port) {
                    const float out_only_apical = 1.0f + 0.5f * p.rec_apical_gain;
                    for (int h = out_only_start; h < H; ++h) {
                        ws.rec_current[h] *= out_only_apical;
                    }
                }
            }
            float cur_l1 = 0.0f;
            for (int h = 0; h < H; ++h) {
                cur_l1 += std::fabs(ws.rec_current[h]);
            }
            ws.rec_current_abs_sum += cur_l1;
            if (cur_l1 > 0.0f) {
                if (p.max_recurrent_hops > 0) rec_hops_used += 1;
                if (!training) ws.nonzero_rec_steps += 1;
            }
        }

        // 5. Hidden LIF integration, refractory, k-WTA, adaptation
        struct Cand {
            float score;
            int32_t idx;
        };
        if (training) {
            std::memset(ws.post_spikes[t], 0, sizeof(float) * H_pad);
        }
        bool emitted_flags[SNN_MAX_H] = {false};
        int cur_spike_cnt = 0;

        auto cmp_cand = [](const Cand& a, const Cand& b) {
            return (a.score > b.score) || (a.score == b.score && a.idx < b.idx);
        };

        if (p.use_port && p.post_onset_hops > 0) {
            Cand c_io[SNN_MAX_H], c_in[SNN_MAX_H], c_out[SNN_MAX_H];
            int n_io_e = 0, n_in_e = 0, n_out_e = 0;
            for (int h = 0; h < H; ++h) {
                float ff_h = (h < out_only_start) ? ws.current_ff[h] : 0.0f;
                float v = ws.hidden_membrane[h] * p.hidden_decay + ff_h +
                          (compute_rec ? ws.rec_current[h] : 0.0f);
                if (p.hidden_refractory_steps > 0 && ws.can_fire_at[h] > t) {
                    v = 0.0f;
                }
                ws.voltage[h] = v;
                if (compute_rec) ws.last_rec_v[h] = v;
                float base_thr = (h >= out_only_start) ? (p.hidden_threshold * p.port_rec_thr_scale) : p.hidden_threshold;
                float eff_thr = base_thr + (p.hidden_adapt_jump > 0.0f ? ws.adapt_thresh[h] : 0.0f);
                if (v >= eff_thr) {
                    ws.candidate_count[h] += 1.0f;
                    float sc = v - eff_thr;
                    if (h < in_only_start) c_io[n_io_e++] = {sc, h};
                    else if (h < out_only_start) c_in[n_in_e++] = {sc, h};
                    else c_out[n_out_e++] = {sc, h};
                }
            }
            const int k_io = std::max(2, std::min(in_only_start, (int)std::floor((float)in_only_start * 0.22f + 0.5f)));
            const int k_in = std::min(p.n_spec, std::max(1, (k * 7 + 4) / 8));
            const int k_out = std::min(p.n_spec, k);
            auto emit_group = [&](Cand* arr, int n_e, int quota) {
                if (n_e <= 0 || quota <= 0) return;
                int take = n_e;
                if (n_e > quota) {
                    std::nth_element(arr, arr + quota, arr + n_e, cmp_cand);
                    take = quota;
                }
                for (int c_i = 0; c_i < take; ++c_i) {
                    int h = arr[c_i].idx;
                    emitted_flags[h] = true;
                    ws.step_spike_idx[t][cur_spike_cnt++] = h;
                    ws.hidden_count[h] += 1.0f;
                    if (training) ws.post_spikes[t][h] = 1.0f;
                    if (p.hidden_refractory_steps > 0) {
                        ws.can_fire_at[h] = t + p.hidden_refractory_steps + 1;
                    }
                }
            };
            emit_group(c_io, n_io_e, k_io);
            emit_group(c_in, n_in_e, k_in);
            emit_group(c_out, n_out_e, k_out);
        } else {
            Cand cands[SNN_MAX_H];
            int n_elig = 0;
            for (int h = 0; h < H; ++h) {
                float v = ws.hidden_membrane[h] * p.hidden_decay + ws.current_ff[h] +
                          (compute_rec ? ws.rec_current[h] : 0.0f);
                if (p.hidden_refractory_steps > 0 && ws.can_fire_at[h] > t) {
                    v = 0.0f;
                }
                ws.voltage[h] = v;
                if (compute_rec && p.post_onset_hops > 0) ws.last_rec_v[h] = v;
                float base_thr = (p.use_port && h >= out_only_start)
                                     ? (p.hidden_threshold * p.port_rec_thr_scale)
                                     : p.hidden_threshold;
                float eff_thr = base_thr + (p.hidden_adapt_jump > 0.0f ? ws.adapt_thresh[h] : 0.0f);
                if (v >= eff_thr) {
                    ws.candidate_count[h] += 1.0f;
                    float sc = p.use_port ? (v - eff_thr)
                                          : (p.hidden_adapt_jump > 0.0f ? (v - ws.adapt_thresh[h]) : v);
                    cands[n_elig++] = {sc, h};
                }
            }
            if (n_elig > 0) {
                int take = n_elig;
                if (n_elig > k && k < H) {
                    std::nth_element(cands, cands + k, cands + n_elig, cmp_cand);
                    take = k;
                }
                for (int c_i = 0; c_i < take; ++c_i) {
                    int h = cands[c_i].idx;
                    emitted_flags[h] = true;
                    ws.step_spike_idx[t][cur_spike_cnt++] = h;
                    ws.hidden_count[h] += 1.0f;
                    if (training) ws.post_spikes[t][h] = 1.0f;
                    if (p.hidden_refractory_steps > 0) {
                        ws.can_fire_at[h] = t + p.hidden_refractory_steps + 1;
                    }
                }
            }
        }
        ws.step_spike_cnt[t] = cur_spike_cnt;
        if (cur_spike_cnt > 0 && onset_t < 0) onset_t = t;

        // Update hidden membrane, adapt_thresh, and pre_trace
        const bool burst_sub_reset = (p.post_onset_hops > 0) && (cur_spike_cnt > 0);
        for (int h = 0; h < H; ++h) {
            float base_thr = (p.use_port && h >= out_only_start)
                                 ? (p.hidden_threshold * p.port_rec_thr_scale)
                                 : p.hidden_threshold;
            float eff_thr = base_thr + (p.hidden_adapt_jump > 0.0f ? ws.adapt_thresh[h] : 0.0f);
            float v = ws.voltage[h];
            bool elig = (v >= eff_thr);
            bool emit = emitted_flags[h];
            float next_v = burst_sub_reset ? 0.0f : (emit ? (v - eff_thr) : ((p.reset_suppressed && elig) ? 0.0f : v));
            ws.hidden_membrane[h] = next_v;
            if (p.hidden_adapt_jump > 0.0f) {
                ws.adapt_thresh[h] = ws.adapt_thresh[h] * p.hidden_adapt_decay + (emit ? p.hidden_adapt_jump : 0.0f);
            }
            ws.pre_trace[h] = ws.pre_trace[h] * p.pre_decay + (emit ? 1.0f : 0.0f);
        }

        // 6. Output layer integration & decision
        if (p.out_urgency_hold > 0.0f && pre_seen) urgency_decay *= 0.5f;
        if (p.out_conflict_margin > 0.0f && pre_seen) conflict_decay *= 0.5f;
        if (cur_spike_cnt > 0) pre_seen = true;

        float out_cur[SNN_MAX_C];
        for (int c = 0; c < C; ++c) {
            const float* w_row = W_out + (size_t)c * H_pad;
            float sum = 0.0f;
            for (int s = 0; s < cur_spike_cnt; ++s) {
                sum += w_row[ws.step_spike_idx[t][s]];
            }
            out_cur[c] = sum * inv_out_div;
        }
        if (p.out_lateral_inh > 0.0f) {
            float pos_sum = 0.0f;
            for (int c = 0; c < C; ++c) {
                if (out_cur[c] > 0.0f) pos_sum += out_cur[c];
            }
            float inh = p.out_lateral_inh * (pos_sum / (float)C);
            for (int c = 0; c < C; ++c) out_cur[c] -= inh;
        }
        if (p.out_syn_beta > 0.0f) {
            float one_minus = 1.0f - p.out_syn_beta;
            for (int c = 0; c < C; ++c) {
                ws.out_syn_current[c] = ws.out_syn_current[c] * p.out_syn_beta + one_minus * out_cur[c];
                out_cur[c] = ws.out_syn_current[c];
            }
        }

        float out_v[SNN_MAX_C];
        for (int c = 0; c < C; ++c) {
            out_v[c] = ws.output_membrane[c] * p.output_decay + out_cur[c];
        }

        const bool deliberation_ready = (p.post_onset_hops <= 0) || ((onset_t >= 0) && ((t - onset_t) >= p.post_onset_hops));
        if (!deliberation_ready && t < T - 1) {
            for (int c = 0; c < C; ++c) ws.output_membrane[c] = out_v[c];
            ws.simulated_steps = t + 1;
            prev_spike_cnt = cur_spike_cnt;
            continue;
        }

        float eff_out_thr = (p.out_urgency_hold > 0.0f)
                                ? (p.output_threshold * (1.0f + p.out_urgency_hold * urgency_decay))
                                : p.output_threshold;
        bool emitted_out[SNN_MAX_C];
        for (int c = 0; c < C; ++c) {
            emitted_out[c] = (out_v[c] >= eff_out_thr);
        }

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
            float req_gap = p.output_threshold * p.out_conflict_margin * conflict_decay;
            if ((top1 - top2) < req_gap) {
                for (int c = 0; c < C; ++c) emitted_out[c] = false;
            }
        }

        for (int c = 0; c < C; ++c) {
            if (emitted_out[c]) {
                ws.output_membrane[c] = out_v[c] - eff_out_thr;
                ws.output_count[c] += 1.0f;
                if (ws.first_steps[c] == T) ws.first_steps[c] = t;
            } else {
                ws.output_membrane[c] = out_v[c];
            }
        }

        bool new_decision = false;
        float eval_v[SNN_MAX_C];
        float cand_v[SNN_MAX_C];
        bool tie_mask[SNN_MAX_C];

        if (p.out_spike_target <= 1) {
            for (int c = 0; c < C; ++c) {
                if (emitted_out[c]) new_decision = true;
                eval_v[c] = out_v[c];
                cand_v[c] = emitted_out[c] ? out_v[c] : -1e30f;
                tie_mask[c] = emitted_out[c];
            }
        } else {
            bool primary_dec = false;
            bool reached_m[SNN_MAX_C];
            float out_cnt_sum = 0.0f;
            for (int c = 0; c < C; ++c) {
                reached_m[c] = emitted_out[c] && (ws.output_count[c] >= (float)p.out_spike_target);
                if (reached_m[c]) primary_dec = true;
                out_cnt_sum += ws.output_count[c];
            }
            bool fallback_dec = (t == T - 1) && (!primary_dec) && (out_cnt_sum > 0.0f);
            new_decision = primary_dec || fallback_dec;
            for (int c = 0; c < C; ++c) {
                bool ec = primary_dec ? reached_m[c] : (ws.output_count[c] > 0.0f);
                tie_mask[c] = ec;
                eval_v[c] = ws.output_count[c] * p.output_threshold + ws.output_membrane[c];
                cand_v[c] = ec ? (ws.output_count[c] * 100.0f + ws.output_membrane[c]) : -1e30f;
            }
        }

        ws.simulated_steps = t + 1;

        if (new_decision) {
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
                    std::swap(top1_v, top2_v);
                    std::swap(top1_i, top2_i);
                }
                for (int c = 2; c < C; ++c) {
                    float ev = eval_v[c];
                    if (ev > top1_v) {
                        top2_v = top1_v;
                        top2_i = top1_i;
                        top1_v = ev;
                        top1_i = c;
                    } else if (ev > top2_v) {
                        top2_v = ev;
                        top2_i = c;
                    }
                }
                float gap = top1_v - top2_v;
                ws.decision_rival_gap = gap > 0.0f ? gap : 0.0f;
                if (track_rival1) {
                    ws.decision_rival_idx = (top1_i == winner) ? top2_i : top1_i;
                    ws.decision_rival_v = (top1_i == winner) ? top2_v : top1_v;
                }
                if (p.out_d2_surround > 0.0f) {
                    for (int c = 0; c < C; ++c) ws.decision_voltages[c] = eval_v[c];
                }
            }

            int n_ties = 0, n_exact = 0;
            for (int c = 0; c < C; ++c) {
                if (tie_mask[c]) {
                    n_ties++;
                    if (cand_v[c] == best_cv) n_exact++;
                }
            }
            ws.prediction = winner;
            ws.decision_step = t;
            ws.ties = (n_ties > 1);
            ws.exact_ties = (n_exact > 1);
            std::memcpy(ws.eligibility_at_dec, ws.pre_trace, sizeof(float) * H_pad);
            break;
        } else if (p.post_onset_hops > 0 && t == T - 1) {
            if (C >= 1) {
                int best_c = 0;
                float best_v = out_v[0];
                for (int c = 1; c < C; ++c) {
                    if (out_v[c] > best_v) {
                        best_v = out_v[c];
                        best_c = c;
                    }
                }
                ws.decision_rival_idx = best_c;
                ws.decision_rival_v = best_v;
                if (p.out_d2_surround > 0.0f) {
                    for (int c = 0; c < C; ++c) ws.decision_voltages[c] = out_v[c];
                }
            }
            std::memcpy(ws.eligibility_at_dec, ws.pre_trace, sizeof(float) * H_pad);
        }

        prev_spike_cnt = cur_spike_cnt;
    }

    int tail_steps = T - 1 - ws.decision_step;
    if (tail_steps < 0) tail_steps = 0;
    float tail_factor = std::pow(p.eligibility_decay, (float)tail_steps);
    __m256 vtf = _mm256_set1_ps(tail_factor);
    for (int h = 0; h < H_pad; h += 8) {
        _mm256_store_ps(ws.eligibility + h, _mm256_mul_ps(_mm256_load_ps(ws.eligibility_at_dec + h), vtf));
    }
}

void accumulate_sample_stats(
    const SampleWorkspace& ws,
    int32_t target,
    const SNNParams& p,
    EpochStats& st
) {
    const int D = p.D;
    const int H = p.H;
    const int C = p.C;
    const int T = p.T;
    const float inv_eff = 1.0f / (float)ws.effective_steps;

    st.total += 1;
    st.effective_step_sum += ws.effective_steps;
    st.effective_step_histogram[ws.effective_steps - 1] += 1;
    if (ws.exact_ties) st.first_spike_exact_tie_count += 1;

    if (ws.prediction >= 0) {
        st.decision_count += 1;
        st.timed_decision_count += 1;
        st.decision_step_sum += (ws.decision_step + 1);
        st.decision_step_histogram[ws.decision_step] += 1;
        st.class_decision_counts[ws.prediction] += 1;
        if (ws.prediction == target) st.correct += 1;
        if (ws.ties) st.first_spike_tie_count += 1;
    }

    st.recurrent_current_abs_sum += (double)ws.rec_current_abs_sum / ((double)ws.effective_steps * (double)H);

    double rec_pre_sum_all = 0.0;
    double hid_cnt_sum = 0.0;
    double cand_cnt_sum = 0.0;
    int hid_pos_cnt = 0;
    for (int h = 0; h < H; ++h) {
        rec_pre_sum_all += (double)ws.rec_pre_sum[h];
        float hc = ws.hidden_count[h];
        hid_cnt_sum += (double)hc;
        cand_cnt_sum += (double)ws.candidate_count[h];
        if (hc > 0.0f) {
            hid_pos_cnt += 1;
            st.winners[h] += 1.0;
        }
    }
    st.recurrent_pre_rate_sum += (rec_pre_sum_all * (double)inv_eff) / (double)H;
    st.hidden_active_sum += (double)hid_pos_cnt / (double)H;
    st.hidden_mean_sum += (hid_cnt_sum * (double)inv_eff) / (double)H;
    st.raw_mean_sum += (cand_cnt_sum * (double)inv_eff) / (double)H;

    double in_sum_all = 0.0;
    for (int i = 0; i < D; ++i) in_sum_all += (double)ws.input_sum[i];
    st.input_rate_sum += (in_sum_all * (double)inv_eff) / (double)D;

    double out_rate_all = 0.0;
    for (int c = 0; c < C; ++c) {
        double r = (double)ws.output_count[c] * (double)inv_eff;
        out_rate_all += r;
        st.output_spikes[c] += r;
    }
    st.output_rate_sum += out_rate_all / (double)C;
    if (out_rate_all == 0.0) st.output_silent_sum += 1.0;

    // Logits, Cross-Entropy, Confidence, Entropy
    float logits[SNN_MAX_C];
    float max_l = -1e30f;
    const float inv_temp = 1.0f / p.readout_temperature;
    for (int c = 0; c < C; ++c) {
        float sc = (float)(T - ws.first_steps[c]) + ((ws.prediction == c) ? 0.25f : 0.0f);
        float lg = sc * inv_temp;
        logits[c] = lg;
        if (lg > max_l) max_l = lg;
    }
    double sum_exp = 0.0;
    double exps[SNN_MAX_C];
    for (int c = 0; c < C; ++c) {
        double e = std::exp((double)(logits[c] - max_l));
        exps[c] = e;
        sum_exp += e;
    }
    st.loss_sum += ((double)max_l + std::log(sum_exp) - (double)logits[target]);
    double max_p = 0.0;
    double ent = 0.0;
    for (int c = 0; c < C; ++c) {
        double pr = exps[c] / sum_exp;
        if (pr > max_p) max_p = pr;
        double pcl = pr > 1e-12 ? pr : 1e-12;
        ent -= pr * std::log(pcl);
    }
    st.confidence_sum += max_p;
    st.entropy_sum += ent;
}

void apply_homeo_floor_cpu(
    float* __restrict__ W_rec_T,
    float* __restrict__ rec_row_l1,
    const float* __restrict__ rec_l1_budget,
    const SNNParams& p
) {
    if (p.rec_homeo_floor <= 0.0f) return;
    const int H = p.H;
    const int H_pad = p.H_pad;
    int boost_rows[SNN_MAX_H];
    float boost_scales[SNN_MAX_H];
    int n_boost = 0;

    for (int h = 0; h < H; ++h) {
        float floor_target = rec_l1_budget[h] * p.rec_homeo_floor;
        if (rec_row_l1[h] < floor_target) {
            float ft_c = floor_target > 1e-12f ? floor_target : 1e-12f;
            float lr_log = std::log(ft_c) - std::log(rec_row_l1[h] + 1e-12f);
            if (lr_log < 0.0f) lr_log = 0.0f;
            if (lr_log > 2.0f) lr_log = 2.0f;
            boost_rows[n_boost] = h;
            boost_scales[n_boost] = std::exp(0.025f * lr_log);
            n_boost++;
        }
    }
    if (n_boost == 0) return;

    float new_l1[SNN_MAX_H];
    for (int b = 0; b < n_boost; ++b) new_l1[b] = 0.0f;

    for (int pre = 0; pre < H; ++pre) {
        float* row_ptr = W_rec_T + (size_t)pre * H_pad;
        for (int b = 0; b < n_boost; ++b) {
            int h = boost_rows[b];
            float v = (!p.allow_self && pre == h) ? 0.0f : (row_ptr[h] * boost_scales[b]);
            row_ptr[h] = v;
            new_l1[b] += std::fabs(v);
        }
    }
    for (int b = 0; b < n_boost; ++b) {
        rec_row_l1[boost_rows[b]] = new_l1[b];
    }
}

void update_weights_single_sample(
    float* __restrict__ W_in_T,
    float* __restrict__ W_rec_T,
    float* __restrict__ W_out,
    const float* __restrict__ base_b,
    const float* __restrict__ rec_l1_budget,
    float* __restrict__ rec_row_l1,
    const SampleWorkspace& ws,
    int32_t target,
    const SNNParams& p,
    EpochStats& st
) {
    const int D = p.D;
    const int H = p.H;
    const int H_pad = p.H_pad;
    const int C = p.C;
    const float inv_eff = 1.0f / (float)ws.effective_steps;
    const bool correct = (ws.prediction >= 0) && (ws.prediction == target);

    float hidden_mod = 0.0f;
    if (p.in_err_ach > 0.0f) {
        hidden_mod = correct ? p.global_reward_pos : (p.in_err_ach * p.global_reward_pos);
    } else {
        hidden_mod = correct ? p.global_reward_pos : 0.0f;
    }

    double lr_in_d = (double)p.lr_in;
    double lr_out_d = (double)p.lr_out;
    if (p.rpe_rival_tau > 0.0f && correct) {
        double rpe_scale = std::max((double)p.rpe_min_floor, std::exp(-(double)ws.decision_rival_gap / (double)p.rpe_rival_tau));
        lr_in_d *= rpe_scale;
        lr_out_d *= rpe_scale;
    }
    const float lr_in = (float)lr_in_d;
    const float lr_out = (float)lr_out_d;
    const int out_only_start = p.use_port ? (H - p.n_spec) : H;
    const int in_only_start = p.use_port ? (H - 2 * p.n_spec) : H;

    // 1. Sparse W_in Oja plasticity (full 24-bit mantissa precision: w + rlr * (hebb - damp), avoiding 1.0f - eps truncation!)
    if (lr_in > 0.0f && hidden_mod != 0.0f) {
        int32_t act_rows[SNN_MAX_H];
        float rlr_r[SNN_MAX_H];
        float hebb_c_r[SNN_MAX_H];
        float damp_c_r[SNN_MAX_H];
        float rlr_damp_r[SNN_MAX_H];
        int n_rows = 0;

        float max_hc_v = -1e30f;
        if (p.in_winner_spec > 0.0f) {
            for (int h = 0; h < out_only_start; ++h) {
                if (ws.hidden_count[h] > 0.0f && ws.voltage[h] > max_hc_v) max_hc_v = ws.voltage[h];
            }
        }
        for (int h = 0; h < out_only_start; ++h) {
            if (ws.hidden_count[h] > 0.0f) {
                float yh = ws.hidden_count[h] * inv_eff;
                float spec_gate = 1.0f;
                if (p.in_winner_spec > 0.0f) {
                    float rel_v = (max_hc_v > 1e-6f) ? std::max(0.0f, ws.voltage[h] / max_hc_v) : 1.0f;
                    float r2 = rel_v * rel_v;
                    spec_gate = (1.0f - p.in_winner_spec) + p.in_winner_spec * (r2 * r2);
                }
                float rlr = lr_in * base_b[h] * spec_gate;
                float hc = p.coeff * hidden_mod * yh;
                float dc = p.coeff * p.beta_in * std::fabs(hidden_mod) * (yh * yh);
                act_rows[n_rows] = h;
                rlr_r[n_rows] = rlr;
                hebb_c_r[n_rows] = hc;
                damp_c_r[n_rows] = dc;
                rlr_damp_r[n_rows] = rlr * dc;
                n_rows++;
            }
        }
        if (n_rows > 0) {
            for (int i = 0; i < D; ++i) {
                float* w_in_row = W_in_T + (size_t)i * H_pad;
                float xi = ws.input_sum[i] * inv_eff;
                if (xi != 0.0f) {
                    for (int r = 0; r < n_rows; ++r) {
                        int h = act_rows[r];
                        float w = w_in_row[h];
                        w_in_row[h] = w + rlr_r[r] * (hebb_c_r[r] * xi - damp_c_r[r] * w);
                    }
                } else {
                    for (int r = 0; r < n_rows; ++r) {
                        int h = act_rows[r];
                        float w = w_in_row[h];
                        w_in_row[h] = w - rlr_damp_r[r] * w;
                    }
                }
            }
        }
    }

    // 2. Output first-spike R-STDP plasticity
    if (lr_out > 0.0f) {
        const bool valid = (ws.prediction >= 0) && (ws.prediction < C);
        float elig_sum = 0.0f;
        for (int h = 0; h < H; ++h) elig_sum += ws.eligibility[h];
        const bool has_elig = (elig_sum > 0.0f);

        float modulation[SNN_MAX_C];
        for (int c = 0; c < C; ++c) modulation[c] = 0.0f;
        bool target_corr = false;

        if (valid && has_elig) {
            modulation[ws.prediction] = correct ? p.global_reward_pos : -p.global_reward_neg;
            if (p.correct_class_boost_on_error > 0.0f && !correct) {
                target_corr = true;
                modulation[target] += p.correct_class_boost_on_error;
            }
            if ((p.out_rival_ltd > 0.0f || p.out_d2_surround > 0.0f) && correct) {
                double tau = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                double surprise = std::exp(-(double)ws.decision_rival_gap / tau);
                double rpe_div = (p.rpe_rival_tau > 0.0f)
                                     ? std::max(std::max(1e-4, (double)p.rpe_min_floor), surprise)
                                     : 1.0;
                if (p.out_rival_ltd > 0.0f && ws.decision_rival_v > 0.0f && ws.decision_rival_idx != ws.prediction) {
                    double vr = std::min(1.0, std::max(0.0, (double)ws.decision_rival_v / (double)p.output_threshold));
                    modulation[ws.decision_rival_idx] -= (float)((double)p.out_rival_ltd * (surprise / rpe_div) * vr);
                }
                if (p.out_d2_surround > 0.0f) {
                    double scale_surr = (double)p.out_d2_surround * (surprise / rpe_div);
                    for (int c = 0; c < C; ++c) {
                        if (c == ws.prediction || (p.out_rival_ltd > 0.0f && c == ws.decision_rival_idx)) continue;
                        double vc = (double)ws.decision_voltages[c];
                        if (vc > 0.0) {
                            double vr = std::min(1.0, vc / (double)p.output_threshold);
                            modulation[c] -= (float)(scale_surr * (vr * vr));
                        }
                    }
                }
            }
        } else if (p.post_onset_hops > 0 && !valid && has_elig && p.correct_class_boost_on_error > 0.0f) {
            target_corr = true;
            modulation[target] += p.correct_class_boost_on_error;
        }

        int active_cls[SNN_MAX_C];
        int n_act_cls = 0;
        for (int c = 0; c < C; ++c) {
            if (modulation[c] != 0.0f) active_cls[n_act_cls++] = c;
        }
        if (n_act_cls > 0) {
            for (int ci = 0; ci < n_act_cls; ++ci) {
                int c = active_cls[ci];
                float mod_c = modulation[c];
                float out_rate_c = ws.output_count[c] * inv_eff;
                float damp_c = p.coeff * p.beta_out * std::fabs(mod_c) * (out_rate_c * out_rate_c);
                float* w_row = W_out + (size_t)c * H_pad;
                for (int h = 0; h < H; ++h) {
                    if (p.use_port && h >= in_only_start && h < out_only_start) {
                        w_row[h] = 0.0f;
                        continue;
                    }
                    float raw_d = p.coeff * mod_c * ws.eligibility[h];
                    float w = w_row[h];
                    float soft_d = (raw_d >= 0.0f) ? (raw_d * (p.w_max - w)) : (raw_d * (w - p.w_min));
                    float cand = w + (lr_out * base_b[h]) * (soft_d - damp_c * w);
                    if (cand < p.w_min) cand = p.w_min;
                    if (cand > p.w_max) cand = p.w_max;
                    w_row[h] = cand;
                }
            }
            st.successful_output_update_calls += 1;
            st.active_row_update_events += n_act_cls;
            if (target_corr) st.target_correction_samples += 1;
        }
    }

    // 3. Recurrent plasticity (Causal Oja on correct, or Apical Broadcast Error on wrong/silent)
    if (p.lr_rec <= 0.0f || p.global_reward_pos <= 0.0f) return;

    const int used_steps = ws.simulated_steps;
    if (p.post_onset_hops > 0) {
        if (used_steps < 2) return;
        int act_t[SNN_MAX_T];
        int n_act_t = 0;
        for (int t = 1; t < used_steps; ++t) {
            if (ws.step_spike_cnt[t - 1] > 0) act_t[n_act_t++] = t;
        }
        if (n_act_t == 0) return;

        uint64_t pre_step_mask[SNN_MAX_H];
        int32_t act_pre_list[SNN_MAX_H];
        int n_act_pre = 0;
        std::memset(pre_step_mask, 0, sizeof(uint64_t) * H);
        for (int ti = 0; ti < n_act_t; ++ti) {
            int t = act_t[ti];
            int cnt = ws.step_spike_cnt[t - 1];
            const int32_t* sp_idx = ws.step_spike_idx[t - 1];
            uint64_t bit = (1ULL << ti);
            for (int s = 0; s < cnt; ++s) {
                int pre_h = sp_idx[s];
                if (pre_step_mask[pre_h] == 0ULL) act_pre_list[n_act_pre++] = pre_h;
                pre_step_mask[pre_h] |= bit;
            }
        }
        if (n_act_pre == 0) return;

        double rpe_s = 1.0;
        if (p.rpe_rival_tau > 0.0f && correct) {
            rpe_s = std::max((double)p.rpe_min_floor, std::exp(-(double)ws.decision_rival_gap / (double)p.rpe_rival_tau));
        }

        if (p.rec_err_apical > 0.0f) {
            const float btsp_margin = 0.80f;
            const bool need_btsp = (!correct) || (ws.decision_rival_gap < btsp_margin * p.output_threshold);
            if (!need_btsp) return;

            const int rival = correct ? ws.decision_rival_idx
                                      : ((ws.prediction >= 0 && ws.prediction < C && ws.prediction != target)
                                             ? ws.prediction
                                             : ws.decision_rival_idx);
            const float* w_tgt = W_out + (size_t)target * H_pad;
            const bool has_rival = (rival >= 0 && rival < C && rival != target);
            const float* w_riv = has_rival ? (W_out + (size_t)rival * H_pad) : nullptr;
            alignas(64) float apical_n[SNN_MAX_H_PAD];
            float amax = 0.0f;
            for (int h = 0; h < H; ++h) {
                float a = w_tgt[h] - (has_rival ? w_riv[h] : 0.0f);
                apical_n[h] = a;
                float fa = std::fabs(a);
                if (fa > amax) amax = fa;
            }
            if (amax <= 1e-8f) return;
            const float inv_amax = 1.0f / amax;
            for (int h = 0; h < H; ++h) apical_n[h] *= inv_amax;

            alignas(64) float recruit[SNN_MAX_H_PAD];
            std::memset(recruit, 0, sizeof(float) * H_pad);
            if (p.rec_err_recruit > 0.0f) {
                struct RCand { float sc; int32_t idx; };
                RCand rcands[SNN_MAX_H];
                int n_rc = 0;
                const int r_start = p.use_port ? out_only_start : 0;
                for (int h = r_start; h < H; ++h) {
                    if (apical_n[h] > 0.10f) {
                        rcands[n_rc++] = {ws.last_rec_v[h] + 0.05f * apical_n[h], h};
                    }
                }
                const int k_rec_q = p.use_port ? std::min(p.n_spec, p.k) : p.k;
                const int take_rc = std::min(n_rc, k_rec_q);
                if (take_rc > 0) {
                    if (n_rc > take_rc) {
                        std::nth_element(rcands, rcands + take_rc, rcands + n_rc, [](const RCand& a, const RCand& b) {
                            return (a.sc > b.sc) || (a.sc == b.sc && a.idx < b.idx);
                        });
                    }
                    for (int ci = 0; ci < take_rc; ++ci) {
                        int rh = rcands[ci].idx;
                        recruit[rh] = apical_n[rh];
                    }
                }
            }

            const float urg_scale = (!correct) ? 1.0f : (float)rpe_s;
            double eff_lr_d = (double)p.lr_rec * (double)p.rec_err_apical * (double)urg_scale *
                              ((double)p.global_reward_pos / std::max(1.0, (double)ws.effective_steps));
            if (p.rec_ne_boost > 0.0f) eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
            if (correct && p.rec_surprise_boost > 0.0f) {
                double tau_s = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * std::exp(-(double)ws.decision_rival_gap / tau_s));
            }
            const float eff_lr = (float)eff_lr_d;
            const float lo_lim = -p.rec_signed_limit;
            const float hi_lim = p.w_max;

            int32_t rows[SNN_MAX_H];
            uint64_t pmask_vec[SNN_MAX_H];
            float val_spiked[SNN_MAX_H];
            float val_silent[SNN_MAX_H];
            int n_rows = 0;

            for (int h = 0; h < H; ++h) {
                if (p.use_port && h >= in_only_start && h < out_only_start) continue;
                uint64_t pm = 0ULL;
                for (int ti = 0; ti < n_act_t; ++ti) {
                    if (ws.post_spikes[act_t[ti]][h] != 0.0f) pm |= (1ULL << ti);
                }
                const int n_sp = __builtin_popcountll(pm);
                const int n_si = n_act_t - n_sp;
                const float tv1 = apical_n[h];
                const float tv0 = p.rec_err_recruit * recruit[h];
                if ((n_sp > 0 && tv1 != 0.0f) || (n_si > 0 && tv0 != 0.0f)) {
                    int r = n_rows++;
                    rows[r] = h;
                    pmask_vec[r] = pm;
                    float rlr = eff_lr * base_b[h] * p.coeff;
                    val_spiked[r] = rlr * tv1;
                    val_silent[r] = rlr * tv0;
                }
            }
            if (n_rows == 0) return;

            for (int si = 0; si < n_act_pre; ++si) {
                int pre = act_pre_list[si];
                float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                uint64_t qmask = pre_step_mask[pre];
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    float w = w_rec_row[h];
                    if (!p.allow_self && pre == h) {
                        rec_row_l1[h] -= std::fabs(w);
                        w_rec_row[h] = 0.0f;
                        continue;
                    }
                    uint64_t pm = pmask_vec[r];
                    int cnt1 = __builtin_popcountll(qmask & pm);
                    int cnt0 = __builtin_popcountll(qmask & (~pm));
                    float d = (float)cnt1 * val_spiked[r] + (float)cnt0 * val_silent[r];
                    float abs_d = (float)cnt1 * std::fabs(val_spiked[r]) + (float)cnt0 * std::fabs(val_silent[r]);
                    float sd = (d >= 0.0f) ? (d * (hi_lim - w)) : (d * (w - lo_lim));
                    float cand = w + sd - (p.beta_rec * abs_d) * w;
                    if (cand < lo_lim) cand = lo_lim;
                    if (cand > hi_lim) cand = hi_lim;
                    rec_row_l1[h] += (std::fabs(cand) - std::fabs(w));
                    w_rec_row[h] = cand;
                }
            }
            if (p.rec_homeo_floor > 0.0f) {
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    float s_l1 = 0.0f;
                    for (int pre = 0; pre < H; ++pre) s_l1 += std::fabs(W_rec_T[(size_t)pre * H_pad + h]);
                    rec_row_l1[h] = s_l1;
                }
                apply_homeo_floor_cpu(W_rec_T, rec_row_l1, rec_l1_budget, p);
            }
            return;
        } else if (correct) {
            double eff_lr_d = (double)p.lr_rec * rpe_s * ((double)p.global_reward_pos / std::max(1.0, (double)ws.effective_steps));
            if (p.rec_ne_boost > 0.0f) eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
            if (p.rec_surprise_boost > 0.0f) {
                double tau_s = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
                eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * std::exp(-(double)ws.decision_rival_gap / tau_s));
            }
            const float eff_lr = (float)eff_lr_d;
            const bool do_clamp = (p.rec_signed_limit > 0.0f);
            const float lo_lim = -p.rec_signed_limit;
            const float hi_lim = p.w_max;

            int32_t rows[SNN_MAX_H];
            uint64_t pmask_vec[SNN_MAX_H];
            float gain_vec[SNN_MAX_H];
            int n_rows = 0;
            for (int h = 0; h < H; ++h) {
                if (ws.hidden_count[h] > 0.0f) {
                    uint64_t pm = 0ULL;
                    for (int ti = 0; ti < n_act_t; ++ti) {
                        if (ws.post_spikes[act_t[ti]][h] != 0.0f) pm |= (1ULL << ti);
                    }
                    if (pm != 0ULL) {
                        int r = n_rows++;
                        rows[r] = h;
                        pmask_vec[r] = pm;
                        gain_vec[r] = eff_lr * base_b[h] * p.coeff;
                    }
                }
            }
            if (n_rows == 0) return;

            for (int si = 0; si < n_act_pre; ++si) {
                int pre = act_pre_list[si];
                float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
                uint64_t qmask = pre_step_mask[pre];
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    float w = w_rec_row[h];
                    if (!p.allow_self && pre == h) {
                        rec_row_l1[h] -= std::fabs(w);
                        w_rec_row[h] = 0.0f;
                        continue;
                    }
                    int pair_cnt = __builtin_popcountll(qmask & pmask_vec[r]);
                    if (pair_cnt > 0) {
                        float g = (float)pair_cnt * gain_vec[r];
                        float cand = w + g - (p.beta_rec * g) * w;
                        if (do_clamp) {
                            if (cand < lo_lim) cand = lo_lim;
                            if (cand > hi_lim) cand = hi_lim;
                        }
                        rec_row_l1[h] += (std::fabs(cand) - std::fabs(w));
                        w_rec_row[h] = cand;
                    }
                }
            }
            if (p.rec_homeo_floor > 0.0f) {
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    float s_l1 = 0.0f;
                    for (int pre = 0; pre < H; ++pre) s_l1 += std::fabs(W_rec_T[(size_t)pre * H_pad + h]);
                    rec_row_l1[h] = s_l1;
                }
                apply_homeo_floor_cpu(W_rec_T, rec_row_l1, rec_l1_budget, p);
            }
        }
        return;
    }

    if (!correct) {
        if (p.rec_err_apical <= 0.0f || used_steps < 2) return;

        int act_t[SNN_MAX_T];
        int n_act_t = 0;
        for (int t = 1; t < used_steps; ++t) {
            if (ws.step_spike_cnt[t - 1] > 0) act_t[n_act_t++] = t;
        }
        if (n_act_t == 0) return;

        // apical = W_out.T @ err
        alignas(64) float apical_n[SNN_MAX_H_PAD];
        const float* w_tgt = W_out + (size_t)target * H_pad;
        const bool has_wrong_pred = (ws.prediction >= 0 && ws.prediction < C && ws.prediction != target);
        const float* w_prd = has_wrong_pred ? (W_out + (size_t)ws.prediction * H_pad) : nullptr;
        float amax = 0.0f;
        for (int h = 0; h < H; ++h) {
            float a = w_tgt[h] - (has_wrong_pred ? w_prd[h] : 0.0f);
            apical_n[h] = a;
            float fa = std::fabs(a);
            if (fa > amax) amax = fa;
        }
        if (amax <= 1e-8f) return;
        float inv_amax = 1.0f / amax;
        for (int h = 0; h < H; ++h) apical_n[h] *= inv_amax;

        alignas(64) float recruit[SNN_MAX_H_PAD];
        std::memset(recruit, 0, sizeof(float) * H_pad);
        if (p.rec_err_recruit > 0.0f) {
            alignas(64) float basal_drive[SNN_MAX_H_PAD];
            std::memset(basal_drive, 0, sizeof(float) * H_pad);
            for (int i = 0; i < D; ++i) {
                float ir = ws.input_sum[i] * inv_eff;
                if (ir > 0.0f) {
                    avx2_fmadd_vec(basal_drive, W_in_T + (size_t)i * H_pad, ir, H_pad);
                }
            }
            float bmax = 0.0f;
            for (int h = 0; h < H; ++h) {
                if (basal_drive[h] < 0.0f) basal_drive[h] = 0.0f;
                if (basal_drive[h] > bmax) bmax = basal_drive[h];
            }
            struct RCand {
                float sc;
                int32_t idx;
            };
            RCand rcands[SNN_MAX_H];
            for (int h = 0; h < H; ++h) {
                float bg = 1.0f;
                if (bmax > 1e-8f) {
                    bg = (p.use_port && h >= out_only_start) ? 1.0f : (0.15f + 0.85f * (basal_drive[h] / bmax));
                }
                float ap_pos = apical_n[h] > 0.0f ? apical_n[h] : 0.0f;
                rcands[h] = {ap_pos * bg, h};
            }
            int k_rec = p.k;
            if (k_rec < H) {
                std::nth_element(rcands, rcands + k_rec, rcands + H, [](const RCand& a, const RCand& b) {
                    return (a.sc > b.sc) || (a.sc == b.sc && a.idx < b.idx);
                });
            }
            for (int c_i = 0; c_i < k_rec; ++c_i) {
                recruit[rcands[c_i].idx] = rcands[c_i].sc;
            }
        }

        const float step_w = (1.0f / std::max(1.0f, (float)ws.effective_steps)) * p.global_reward_pos;
        float eff_lr = p.lr_rec * p.rec_err_apical;
        if (p.rec_ne_boost > 0.0f) eff_lr *= (1.0f + p.rec_ne_boost);

        // Identify active post rows where teach[t, h] != 0
        int32_t rows[SNN_MAX_H];
        float teach_mat[SNN_MAX_T][SNN_MAX_H];  // unscaled hebb_err term: teach * coeff * step_w
        float rlr_vec[SNN_MAX_H];
        float damp_c_vec[SNN_MAX_H];
        float rlr_damp_vec[SNN_MAX_H];
        float new_l1[SNN_MAX_H];
        int n_rows = 0;

        for (int h = 0; h < H; ++h) {
            bool any_nz = false;
            float sq_sum = 0.0f;
            float t_tmp[SNN_MAX_T];
            for (int ti = 0; ti < n_act_t; ++ti) {
                int t = act_t[ti];
                float pst = ws.post_spikes[t][h];
                float tv = pst * apical_n[h] + p.rec_err_recruit * recruit[h] * (1.0f - pst);
                t_tmp[ti] = tv;
                if (tv != 0.0f) {
                    any_nz = true;
                    sq_sum += tv * tv;
                }
            }
            if (any_nz) {
                int r = n_rows++;
                rows[r] = h;
                float rlr = eff_lr * base_b[h];
                rlr_vec[r] = rlr;
                float dc = p.coeff * p.beta_rec * (sq_sum * step_w);
                damp_c_vec[r] = dc;
                rlr_damp_vec[r] = rlr * dc;
                new_l1[r] = 0.0f;
                for (int ti = 0; ti < n_act_t; ++ti) {
                    teach_mat[ti][r] = t_tmp[ti] * (p.coeff * step_w);
                }
            }
        }
        if (n_rows == 0) return;

        // Track which pre neurons fired on each active step ti
        uint64_t pre_step_mask[SNN_MAX_H];
        std::memset(pre_step_mask, 0, sizeof(uint64_t) * H);
        for (int ti = 0; ti < n_act_t; ++ti) {
            int t = act_t[ti];
            int cnt = ws.step_spike_cnt[t - 1];
            const int32_t* sp_idx = ws.step_spike_idx[t - 1];
            uint64_t bit = (1ULL << ti);
            for (int s = 0; s < cnt; ++s) {
                pre_step_mask[sp_idx[s]] |= bit;
            }
        }

        const float lo_lim = -p.rec_signed_limit;
        const float hi_lim = p.w_max;

        for (int pre = 0; pre < H; ++pre) {
            float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
            uint64_t mask = pre_step_mask[pre];
            if (mask == 0ULL) {
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    float w = w_rec_row[h];
                    float cand = (!p.allow_self && pre == h) ? 0.0f : (w - rlr_damp_vec[r] * w);
                    if (cand < lo_lim) cand = lo_lim;
                    if (cand > hi_lim) cand = hi_lim;
                    if (!p.allow_self && pre == h) cand = 0.0f;
                    w_rec_row[h] = cand;
                    new_l1[r] += std::fabs(cand);
                }
            } else {
                for (int r = 0; r < n_rows; ++r) {
                    int h = rows[r];
                    if (!p.allow_self && pre == h) {
                        w_rec_row[h] = 0.0f;
                        continue;
                    }
                    float hebb_err = 0.0f;
                    uint64_t m = mask;
                    while (m) {
                        int ti = __builtin_ctzll(m);
                        hebb_err += teach_mat[ti][r];
                        m &= (m - 1);
                    }
                    float w = w_rec_row[h];
                    float cand = w + rlr_vec[r] * (hebb_err - damp_c_vec[r] * w);
                    if (cand < lo_lim) cand = lo_lim;
                    if (cand > hi_lim) cand = hi_lim;
                    w_rec_row[h] = cand;
                    new_l1[r] += std::fabs(cand);
                }
            }
        }
        for (int r = 0; r < n_rows; ++r) {
            rec_row_l1[rows[r]] = new_l1[r];
        }
        apply_homeo_floor_cpu(W_rec_T, rec_row_l1, rec_l1_budget, p);
        return;
    }

    // Correct sample causal Oja update
    bool has_rec_pre = false;
    for (int t = 1; t < used_steps; ++t) {
        if (ws.step_spike_cnt[t - 1] > 0) {
            has_rec_pre = true;
            break;
        }
    }

    double eff_lr_d = (double)p.lr_rec;
    if (p.rec_ne_boost > 0.0f && has_rec_pre) {
        eff_lr_d *= (1.0 + (double)p.rec_ne_boost);
    }
    if (p.rec_surprise_boost > 0.0f && has_rec_pre) {
        double tau = (p.rpe_rival_tau > 0.0f) ? (double)p.rpe_rival_tau : 0.68;
        eff_lr_d *= (1.0 + (double)p.rec_surprise_boost * std::exp(-(double)ws.decision_rival_gap / tau));
    }
    const float eff_lr = (float)eff_lr_d;
    const float step_weight = inv_eff * p.global_reward_pos;

    float step_scale[SNN_MAX_T];
    for (int t = 0; t < used_steps; ++t) {
        bool hp = (t > 0) && (ws.step_spike_cnt[t - 1] > 0);
        step_scale[t] = hp ? 1.0f : p.rec_oja_idle_gamma;
    }

    int32_t rows[SNN_MAX_H];
    uint64_t post_step_mask[SNN_MAX_H];
    float rlr_vec[SNN_MAX_H];
    float hebb_unit_vec[SNN_MAX_H];
    float damp_c_vec[SNN_MAX_H];
    float rlr_damp_vec[SNN_MAX_H];
    float new_l1[SNN_MAX_H];
    int n_rows = 0;

    for (int h = 0; h < H; ++h) {
        if (ws.hidden_count[h] > 0.0f) {
            uint64_t pmask = 0ULL;
            float damp_rate = 0.0f;
            for (int t = 0; t < used_steps; ++t) {
                if (ws.post_spikes[t][h] != 0.0f) {
                    pmask |= (1ULL << t);
                    damp_rate += step_scale[t] * step_weight;
                }
            }
            int r = n_rows++;
            rows[r] = h;
            post_step_mask[r] = pmask;
            float rlr = eff_lr * base_b[h];
            float dc = p.coeff * p.beta_rec * damp_rate;
            rlr_vec[r] = rlr;
            hebb_unit_vec[r] = p.coeff * step_weight;
            damp_c_vec[r] = dc;
            rlr_damp_vec[r] = rlr * dc;
            new_l1[r] = 0.0f;
        }
    }
    if (n_rows == 0) return;

    // For each pre neuron, bit t is set if pre spiked at t-1 (for t >= 1)
    uint64_t pre_step_mask[SNN_MAX_H];
    std::memset(pre_step_mask, 0, sizeof(uint64_t) * H);
    for (int t = 1; t < used_steps; ++t) {
        int cnt = ws.step_spike_cnt[t - 1];
        const int32_t* sp_idx = ws.step_spike_idx[t - 1];
        uint64_t bit = (1ULL << t);
        for (int s = 0; s < cnt; ++s) {
            pre_step_mask[sp_idx[s]] |= bit;
        }
    }

    const bool do_clamp = (p.rec_err_apical > 0.0f) || (p.rec_signed_limit > 0.0f);
    const float lo_lim = -p.rec_signed_limit;
    const float hi_lim = p.w_max;

    for (int pre = 0; pre < H; ++pre) {
        float* w_rec_row = W_rec_T + (size_t)pre * H_pad;
        uint64_t qmask = pre_step_mask[pre];
        if (qmask == 0ULL) {
            for (int r = 0; r < n_rows; ++r) {
                int h = rows[r];
                if (!p.allow_self && pre == h) {
                    w_rec_row[h] = 0.0f;
                    continue;
                }
                float w = w_rec_row[h];
                float cand = w - rlr_damp_vec[r] * w;
                if (do_clamp) {
                    if (cand < lo_lim) cand = lo_lim;
                    if (cand > hi_lim) cand = hi_lim;
                }
                w_rec_row[h] = cand;
                new_l1[r] += std::fabs(cand);
            }
        } else {
            for (int r = 0; r < n_rows; ++r) {
                int h = rows[r];
                if (!p.allow_self && pre == h) {
                    w_rec_row[h] = 0.0f;
                    continue;
                }
                int pair_cnt = __builtin_popcountll(qmask & post_step_mask[r]);
                float w = w_rec_row[h];
                float cand = w + rlr_vec[r] * ((float)pair_cnt * hebb_unit_vec[r] - damp_c_vec[r] * w);
                if (do_clamp) {
                    if (cand < lo_lim) cand = lo_lim;
                    if (cand > hi_lim) cand = hi_lim;
                }
                w_rec_row[h] = cand;
                new_l1[r] += std::fabs(cand);
            }
        }
    }
    for (int r = 0; r < n_rows; ++r) {
        rec_row_l1[rows[r]] = new_l1[r];
    }
    apply_homeo_floor_cpu(W_rec_T, rec_row_l1, rec_l1_budget, p);
}

}  // namespace

extern "C" {

void snn_cpu_train_epoch(
    float* W_in_T,
    float* W_rec_T,
    float* W_out,
    const float* base_b,
    const float* rec_l1_budget,
    float* rec_row_l1,
    const float* images,
    const int32_t* targets,
    const int32_t* shuffle_indices,
    int32_t n_samples,
    const SNNParams* params,
    EpochStats* out_stats
) {
    zero_epoch_stats(out_stats);
    SampleWorkspace ws;
    const SNNParams p = *params;

    for (int32_t step = 0; step < n_samples; ++step) {
        int32_t idx = shuffle_indices[step];
        const float* img = images + (size_t)idx * p.D;
        int32_t tgt = targets[idx];

        forward_single_sample(img, W_in_T, W_rec_T, W_out, p, true, ws);
        accumulate_sample_stats(ws, tgt, p, *out_stats);
        update_weights_single_sample(W_in_T, W_rec_T, W_out, base_b, rec_l1_budget, rec_row_l1, ws, tgt, p, *out_stats);
    }
}

void snn_cpu_eval_dataset(
    const float* W_in_T,
    const float* W_rec_T,
    const float* W_out,
    const float* images,
    const int32_t* targets,
    int32_t n_samples,
    const SNNParams* params,
    int32_t num_threads,
    int32_t want_trace,
    EpochStats* out_stats,
    int32_t* out_predictions,
    int32_t* out_decision_steps,
    int32_t* out_effective_steps,
    float* out_mean_abs_rec_current,
    int32_t* out_nonzero_rec_steps
) {
    zero_epoch_stats(out_stats);
    const SNNParams p = *params;
    const float inv_H = 1.0f / (float)p.H;

    if (num_threads <= 1) {
        SampleWorkspace ws;
        for (int32_t i = 0; i < n_samples; ++i) {
            forward_single_sample(images + (size_t)i * p.D, W_in_T, W_rec_T, W_out, p, false, ws);
            accumulate_sample_stats(ws, targets[i], p, *out_stats);
            if (want_trace) {
                out_predictions[i] = ws.prediction;
                out_decision_steps[i] = ws.decision_step;
                out_effective_steps[i] = ws.effective_steps;
                out_mean_abs_rec_current[i] = ws.rec_current_abs_sum / ((float)ws.effective_steps * (float)p.H);
                out_nonzero_rec_steps[i] = ws.nonzero_rec_steps;
            }
        }
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(num_threads)
    {
        EpochStats local_st;
        zero_epoch_stats(&local_st);
        SampleWorkspace ws;

        #pragma omp for schedule(static)
        for (int32_t i = 0; i < n_samples; ++i) {
            forward_single_sample(images + (size_t)i * p.D, W_in_T, W_rec_T, W_out, p, false, ws);
            accumulate_sample_stats(ws, targets[i], p, local_st);
            if (want_trace) {
                out_predictions[i] = ws.prediction;
                out_decision_steps[i] = ws.decision_step;
                out_effective_steps[i] = ws.effective_steps;
                out_mean_abs_rec_current[i] = (ws.rec_current_abs_sum / (float)ws.effective_steps) * inv_H;
                out_nonzero_rec_steps[i] = ws.nonzero_rec_steps;
            }
        }

        #pragma omp critical
        {
            merge_epoch_stats(out_stats, local_st, p.H, p.T);
        }
    }
#else
    SampleWorkspace ws;
    for (int32_t i = 0; i < n_samples; ++i) {
        forward_single_sample(images + (size_t)i * p.D, W_in_T, W_rec_T, W_out, p, false, ws);
        accumulate_sample_stats(ws, targets[i], p, *out_stats);
        if (want_trace) {
            out_predictions[i] = ws.prediction;
            out_decision_steps[i] = ws.decision_step;
            out_effective_steps[i] = ws.effective_steps;
            out_mean_abs_rec_current[i] = ws.rec_current_abs_sum / ((float)ws.effective_steps * (float)p.H);
            out_nonzero_rec_steps[i] = ws.nonzero_rec_steps;
        }
    }
#endif
}

}  // extern "C"
