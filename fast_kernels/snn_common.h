#pragma once
#include <stdint.h>

#define SNN_MAX_D 784
#define SNN_MAX_H 1024
#define SNN_MAX_H_PAD 1024
#define SNN_MAX_C 10
#define SNN_MAX_T 64

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t D;
    int32_t H;
    int32_t H_pad;
    int32_t C;
    int32_t T;
    int32_t k;

    int32_t recurrent_forward_enabled;
    int32_t reset_suppressed;
    int32_t allow_self;
    int32_t encoding_mode;       // 0 = rate, 1 = current
    int32_t eval_encoding_mode;  // 0 = rate, 1 = current

    float input_scale;
    float hidden_divisor;
    float output_divisor;
    float recurrent_divisor;
    float hidden_decay;
    float output_decay;
    float hidden_threshold;
    float output_threshold;
    float readout_temperature;

    float pre_decay;
    float eligibility_decay;
    float w_min;
    float w_max;
    float coeff;
    float global_reward_pos;
    float global_reward_neg;
    float correct_class_boost_on_error;

    float lr_in;
    float lr_out;
    float lr_rec;
    float beta_in;
    float beta_out;
    float beta_rec;

    // Phase 1 biological mechanisms
    int32_t hidden_refractory_steps;
    float hidden_adapt_jump;
    float hidden_adapt_decay;
    float out_syn_beta;
    float out_lateral_inh;
    float rec_apical_gain;
    float rec_apical_sat;
    float rec_lateral_inh;
    float rpe_rival_tau;
    float rec_ne_boost;
    float rec_surprise_boost;
    float out_rival_ltd;
    float out_d2_surround;
    float in_err_ach;
    float rec_oja_idle_gamma;
    float rec_homeo_floor;
    float out_urgency_hold;

    // Phase 2 capacity expansion mechanisms
    float ff_std_drop;
    float ff_std_floor;
    float rec_err_apical;
    float rec_err_recruit;
    float rec_signed_limit;
    int32_t out_spike_target;
    int32_t max_recurrent_hops;
    int32_t use_port;
    int32_t n_spec;
    float port_rec_thr_scale;
    float out_conflict_margin;
    float rpe_min_floor;
    int32_t post_onset_hops;
    float in_winner_spec;
} SNNParams;

typedef struct {
    int64_t total;
    int64_t correct;
    int64_t decision_count;
    int64_t timed_decision_count;
    int64_t decision_step_sum;
    int64_t effective_step_sum;
    int64_t first_spike_tie_count;
    int64_t first_spike_exact_tie_count;

    int64_t effective_step_histogram[SNN_MAX_T];
    int64_t decision_step_histogram[SNN_MAX_T];
    int64_t class_decision_counts[SNN_MAX_C];

    int64_t successful_output_update_calls;
    int64_t active_row_update_events;
    int64_t target_correction_samples;

    double recurrent_current_abs_sum;
    double recurrent_pre_rate_sum;
    double loss_sum;
    double confidence_sum;
    double entropy_sum;
    double input_rate_sum;
    double output_rate_sum;
    double output_silent_sum;
    double hidden_active_sum;
    double hidden_mean_sum;
    double raw_mean_sum;

    double output_spikes[SNN_MAX_C];
    double winners[SNN_MAX_H];
} EpochStats;

#ifdef __cplusplus
}
#endif
