#!/usr/bin/env python3
"""Single-Layer Recurrent Mesh Spiking Neural Network (SNN) — Online Local Learning & Capacity Expansion Engine.

Trains paired Recurrent (ON) and Feedforward (OFF) arms from identical initial weights (E0), identical per-neuron
multipliers, and identical batch_size=1 online sample streams with zero backpropagation and live publication plotting.
Supports direct matched-configuration evaluation across H = 500 (250K recurrent synapses) and H = 1,000 (1M synapses).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing
import os
import random
import signal
import struct
import time
import traceback
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler, default_collate
from torchvision.datasets import MNIST
import shutil
import subprocess
import sys


# 内置第一阶段代表性锚点配方，并自动加载 capacity_opt/batches/discovered_presets.json 中演进出的新父配方。
DEFAULT_PRESET = 'c1782'
DISCOVERED_PRESETS_PATH = Path(__file__).resolve().parent / 'batches' / 'discovered_presets.json'

PRESETS = {'n678': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.1},
 'n699': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.13},
 'n679': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.216,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.0},
 'n704': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.18},
 'n708': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.006,
          'out_urgency_hold': 0.13},
 'n657': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.06,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.0},
 'n702': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.216,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.075,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.0},
 'n655': {'hidden_size': 1000,
          'refractory_steps': 4,
          'output_threshold': 0.195,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.025,
          'rec_oja_idle_gamma': 0.21,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.015,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.0,
          'out_urgency_hold': 0.0},
 'n661': {'hidden_size': 750,
          'refractory_steps': 4,
          'output_threshold': 0.185,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.2,
          'hidden_adapt_jump': 0.0,
          'out_syn_beta': 0.0,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.5,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.15,
          'rec_surprise_boost': 0.25,
          'rec_homeo_floor': 0.0,
          'out_urgency_hold': 0.0},
 'n621': {'hidden_size': 500,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.204,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.015,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.0},
 'n666': {'hidden_size': 500,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.204,
          'hidden_adapt_jump': 0.04,
          'out_syn_beta': 0.015,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.8,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.02,
          'rec_apical_sat': 1.1,
          'rec_surprise_boost': 0.5,
          'rec_homeo_floor': 0.004,
          'out_urgency_hold': 0.2},
 'n510': {'hidden_size': 500,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.00044,
          'feedback_lr': 0.011444091796875,
          'output_lr': 0.033,
          'rec_oja_idle_gamma': 0.2,
          'hidden_adapt_jump': 0.0,
          'out_syn_beta': 0.0,
          'out_lateral_inh': 0.63,
          'rec_apical_gain': 2.5,
          'rec_lateral_inh': 0.5,
          'rpe_rival_tau': 0.68,
          'rec_ne_boost': 0.85,
          'out_rival_ltd': 0.14,
          'in_err_ach': 0.25,
          'out_d2_surround': 0.0,
          'rec_apical_sat': 0.0,
          'rec_surprise_boost': 0.0,
          'rec_homeo_floor': 0.0,
          'out_urgency_hold': 0.0},
 'm202': {'hidden_size': 500,
          'refractory_steps': 4,
          'output_threshold': 0.15,
          'input_lr': 0.0005,
          'feedback_lr': 0.0057220458984375,
          'output_lr': 0.04875,
          'rec_oja_idle_gamma': 1.0,
          'hidden_adapt_jump': 0.0,
          'out_syn_beta': 0.0,
          'out_lateral_inh': 0.0,
          'rec_apical_gain': 0.0,
          'rec_lateral_inh': 0.0,
          'rpe_rival_tau': 0.0,
          'rec_ne_boost': 0.0,
          'out_rival_ltd': 0.0,
          'in_err_ach': 0.0,
          'out_d2_surround': 0.0,
          'rec_apical_sat': 0.0,
          'rec_surprise_boost': 0.0,
          'rec_homeo_floor': 0.0,
          'out_urgency_hold': 0.0},
 'm384': {'hidden_size': 500,
          'refractory_steps': 3,
          'output_threshold': 0.05,
          'input_lr': 0.0009765625,
          'feedback_lr': 0.00234375,
          'output_lr': 0.0609375,
          'rec_oja_idle_gamma': 1.0,
          'hidden_adapt_jump': 0.0,
          'out_syn_beta': 0.0,
          'out_lateral_inh': 0.0,
          'rec_apical_gain': 0.0,
          'rec_lateral_inh': 0.0,
          'rpe_rival_tau': 0.0,
          'rec_ne_boost': 0.0,
          'out_rival_ltd': 0.0,
          'in_err_ach': 0.0,
          'out_d2_surround': 0.0,
          'rec_apical_sat': 0.0,
          'rec_surprise_boost': 0.0,
          'rec_homeo_floor': 0.0,
          'out_urgency_hold': 0.0}}

PRESET_BENCHMARKS = {'n678': {'role': '【默认总冠军】H=1000 (k=39) 15/15全生物机制满配：全史最高晚窗官方测试 8783.20 (+28.80) + 早窗 985.53 (+1.07)，16:0零误改',
          'early_train_on': 985.53,
          'early_train_off': 984.47,
          'early_delta': 1.07,
          'late_test_on': 8783.2,
          'late_test_off': 8754.4,
          'late_delta': 28.8,
          'stable20': '909/908/915 (-6)',
          'fb_imgs': '193/63.0/51.1',
          'acute_chg': '53/16',
          'both_pass': True},
 'n699': {'role': '【H=1000 全能王】H=1000 (k=39) 15/15全生物机制满配：H=1000双通最大晚胜 8776.45 (+34.70) + 早窗 985.27 (+1.30) '
                  '+ Stable20 910 (+1)，17:0零误改',
          'early_train_on': 985.27,
          'early_train_off': 983.97,
          'early_delta': 1.3,
          'late_test_on': 8776.45,
          'late_test_off': 8741.75,
          'late_delta': 34.7,
          'stable20': '910/910/909 (+1)',
          'fb_imgs': '216/65.9/51.8',
          'acute_chg': '58/18',
          'both_pass': True},
 'n679': {'role': '【全史早窗第一】H=1000 (k=39) 14/15生物机制：全史最高早窗训练 986.57 (+2.63) + 晚测 8766.05 (+24.90) + 晚窗急性改判 48',
          'early_train_on': 986.57,
          'early_train_off': 983.93,
          'early_delta': 2.63,
          'late_test_on': 8766.05,
          'late_test_off': 8741.15,
          'late_delta': 24.9,
          'stable20': '903/898/908 (-5)',
          'fb_imgs': '150/57.5/49.5',
          'acute_chg': '35/48',
          'both_pass': True},
 'n704': {'role': '【H=1000 高回环零误改】H=1000 (k=39) 15/15全生物机制 (urg=0.18)：早窗 985.10 (+1.93)、早测 +22.77、晚测 8763.35 '
                  '(+24.65)、回环图 236/67.9/53.0、28:0零误改',
          'early_train_on': 985.1,
          'early_train_off': 983.17,
          'early_delta': 1.93,
          'late_test_on': 8763.35,
          'late_test_off': 8738.7,
          'late_delta': 24.65,
          'stable20': '908/907/907 (+1)',
          'fb_imgs': '236/67.9/53.0',
          'acute_chg': '60/28',
          'both_pass': True},
 'n708': {'role': '【第1100组里程碑】H=1000 (k=39) 15/15全生物机制 (rhf=0.006)：早窗 985.10 (+1.13) + 晚测 8770.75 (+29.00)',
          'early_train_on': 985.1,
          'early_train_off': 983.97,
          'early_delta': 1.13,
          'late_test_on': 8770.75,
          'late_test_off': 8741.75,
          'late_delta': 29.0,
          'stable20': '905/904/909 (-4)',
          'fb_imgs': '216/66.0/51.6',
          'acute_chg': '57/29',
          'both_pass': True},
 'n657': {'role': '【H=1000 稳态零误改】H=1000 (k=39) 14/15生物机制：早窗 984.30 (+0.37) + 晚测 8772.65 (+31.50) + Stable20 '
                  '916 (+8) + 28:0零误改',
          'early_train_on': 984.3,
          'early_train_off': 983.93,
          'early_delta': 0.37,
          'late_test_on': 8772.65,
          'late_test_off': 8741.15,
          'late_delta': 31.5,
          'stable20': '916/913/908 (+8)',
          'fb_imgs': '152/58.0/46.3',
          'acute_chg': '41/28',
          'both_pass': True},
 'n702': {'role': '【H=1000 强强合流】H=1000 (k=39) 14/15生物机制 (gamma=0.216, syn=0.075)：早窗 986.03 (+1.37, 20胜5负) + '
                  '晚测 8770.85 (+14.65) + 25:0零误改',
          'early_train_on': 986.03,
          'early_train_off': 984.67,
          'early_delta': 1.37,
          'late_test_on': 8770.85,
          'late_test_off': 8756.2,
          'late_delta': 14.65,
          'stable20': '912/909/920 (-8)',
          'fb_imgs': '154/58.8/47.9',
          'acute_chg': '37/25',
          'both_pass': True},
 'n655': {'role': '【全史最深多跳&最高稳态ON】H=1000 (k=39) 13/15生物机制：回环图 697/92.9/58.4 (536张二跳+52张三跳翻转) + Stable20 ON '
                  '927 + 晚测 8765.80 (+6.20)',
          'early_train_on': 977.17,
          'early_train_off': 976.27,
          'early_delta': 0.9,
          'late_test_on': 8765.8,
          'late_test_off': 8759.6,
          'late_delta': 6.2,
          'stable20': '927/925/934 (-7)',
          'fb_imgs': '697/92.9/58.4',
          'acute_chg': '197/24',
          'both_pass': True},
 'n661': {'role': '【H=750 容量档冠军】H=750 (k=29) 11/15生物机制：早窗 979.33 (+2.10) + 晚测 8678.40 (+9.55) + 回环图 '
                  '370/75.5/54.2',
          'early_train_on': 979.33,
          'early_train_off': 977.23,
          'early_delta': 2.1,
          'late_test_on': 8678.4,
          'late_test_off': 8668.85,
          'late_delta': 9.55,
          'stable20': '910/909/905 (+5)',
          'fb_imgs': '370/75.5/54.2',
          'acute_chg': '118/11',
          'both_pass': True},
 'n621': {'role': '【H=500 零死角&37:0纪录】H=500 (k=19) 14/15生物机制：早窗 966.37 (+2.33) + 晚测 8593.35 (+87.40, 20胜0负!) '
                  '+ Stable20 881 (+21) + 全史最高零误改 37:0',
          'early_train_on': 966.37,
          'early_train_off': 964.03,
          'early_delta': 2.33,
          'late_test_on': 8593.35,
          'late_test_off': 8505.95,
          'late_delta': 87.4,
          'stable20': '881/879/860 (+21)',
          'fb_imgs': '314/61.8/50.4',
          'acute_chg': '133/37',
          'both_pass': True},
 'n666': {'role': '【H=500 15/15满配&+4.33纪录】H=500 (k=19) 15/15全生物机制：全史双通最大早胜 966.07 (+4.33) + 晚测 8564.00 '
                  '(+59.25) + 全史最高晚窗急性改判 57',
          'early_train_on': 966.07,
          'early_train_off': 961.73,
          'early_delta': 4.33,
          'late_test_on': 8564.0,
          'late_test_off': 8504.75,
          'late_delta': 59.25,
          'stable20': '880/878/852 (+28)',
          'fb_imgs': '517/85.0/61.2',
          'acute_chg': '202/57',
          'both_pass': True},
 'n510': {'role': '【H=500 晚测最高分】H=500 (k=19) 12/15生物机制：早窗 966.30 (+0.83) + H=500最高双通晚测 8612.50 (+82.15) + '
                  'Stable20 882 (+20)',
          'early_train_on': 966.3,
          'early_train_off': 965.47,
          'early_delta': 0.83,
          'late_test_on': 8612.5,
          'late_test_off': 8530.35,
          'late_delta': 82.15,
          'stable20': '882/881/862 (+20)',
          'fb_imgs': '294/61.0/51.9',
          'acute_chg': '133/6',
          'both_pass': True},
 'm202': {'role': '【历史500神经元基线】H=500 (k=19) 0/15原生基线：早窗 954.97 (+1.20) + 晚测 8333.20 (+60.65) + Stable20 696 '
                  '(+8) + 回环图 48/34.8/44.1',
          'early_train_on': 954.97,
          'early_train_off': 953.77,
          'early_delta': 1.2,
          'late_test_on': 8333.2,
          'late_test_off': 8272.55,
          'late_delta': 60.65,
          'stable20': '696/696/688 (+8)',
          'fb_imgs': '48/34.8/44.1',
          'acute_chg': '2/0',
          'both_pass': True},
 'm384': {'role': '【历史500神经元对照】H=500 (k=19) 0/15原生高增益对照：早窗 938.00 (+2.03) + 晚测 8063.35 (+73.10) + Stable20 '
                  '661 (+60)',
          'early_train_on': 938.0,
          'early_train_off': 935.97,
          'early_delta': 2.03,
          'late_test_on': 8063.35,
          'late_test_off': 7990.25,
          'late_delta': 73.1,
          'stable20': '661/661/601 (+60)',
          'fb_imgs': '0/0.0/0.0',
          'acute_chg': '0/0',
          'both_pass': True}}

# 内置第二阶段五生物特征默认总冠军 (c1107, Bio#=5, PeakON=100.00%, GapExp=+99.56% / c1410 GapExp=+99.68% / c1211 Bio#=8 GapExp=+99.91%) 与 Batch 01-158 双轮 (5->10->5) 呼吸演进代表配方（零外部 JSON 依赖自包含）
_BUILTIN_PHASE2_PRESETS = {
    "c001": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.25,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.63,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.015,
        "out_urgency_hold": 0.2,
        "output_lr": 0.033,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.8,
        "rec_apical_sat": 1.1,
        "rec_err_apical": 0.0,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.5,
        "rec_ne_boost": 0.85,
        "rec_oja_beta": 6.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 4,
        "rpe_rival_tau": 0.68
    },
    "c110": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.25,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.63,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.015,
        "out_urgency_hold": 0.2,
        "output_lr": 0.033,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.8,
        "rec_apical_sat": 1.1,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.5,
        "rec_ne_boost": 0.85,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.35,
        "rec_sqrt_k_scale": 0.45,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c348": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c351": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c355": {
        "feedback_lr": 0.025,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c361": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.45,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c362": {
        "feedback_lr": 0.011444091796875,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c365": {
        "feedback_lr": 0.025,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 1.8,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c386": {
        "feedback_lr": 0.022,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.45,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c416": {
        "feedback_lr": 0.022,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c458": {
        "feedback_lr": 0.022,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.75,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c459": {
        "feedback_lr": 0.018,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c501": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.45,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c519": {
        "feedback_lr": 0.025,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 2.4,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.45,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c523": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.25,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.45,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c533": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.45,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c558": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 1.9,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.45,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c569": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.25,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c582": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.012,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.25,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c583": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.6,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c609": {
        "feedback_lr": 0.0155,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.25,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c663": {
        "feedback_lr": 0.018,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 3.0,
        "rec_oja_idle_gamma": 0.204,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c664": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.0,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 1.8,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c688": {
        "feedback_lr": 0.02,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.2,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 2.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.0,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 1.2,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c700": {
        "feedback_lr": 0.025,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.04,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.15,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 0.55,
        "rec_err_recruit": 0.5,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 4.5,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 4,
        "rpe_min_floor": 0.1,
        "rpe_rival_tau": 0.13
    },
    "c703": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.005,
        "rpe_rival_tau": 0.11
    },
    "c710": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c736": {
        "feedback_lr": 0.045,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.72,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.005,
        "rpe_rival_tau": 0.11
    },
    "c744": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.005,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.005,
        "rpe_rival_tau": 0.11
    },
    "c755": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.005,
        "rpe_rival_tau": 0.11
    },
    "c757": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c780": {
        "feedback_lr": 0.045,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c786": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.005,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c788": {
        "feedback_lr": 0.025,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.012,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c795": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.55,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c810": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.012,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c818": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c822": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.012,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c863": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.6,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c870": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.18,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.032,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c872": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c878": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.18,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c885": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.55,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c899": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.6,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c908": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c942": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.6,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c951": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c958": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.35,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c965": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.18,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.004,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 0.25,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 1.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1018": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 1.8,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.65,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1040": {
        "feedback_lr": 0.045,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1054": {
        "feedback_lr": 0.035,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1056": {
        "feedback_lr": 0.045,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.005,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1059": {
        "feedback_lr": 0.045,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "input_lr": 0.00044,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.027,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.2,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.002,
        "rpe_rival_tau": 0.11
    },
    "c1066": {
        "feedback_lr": 0.055,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 500,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.0,
        "input_lr": 0.0001,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.02,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.022,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.85,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1089": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 3.0,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 1.05,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1107": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1141": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1145": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1147": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.78,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1174": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.9,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1179": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.9,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1194": {
        "feedback_lr": 0.055,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.9,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1211": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.1,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1225": {
        "feedback_lr": 0.055,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.85,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.9,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1234": {
        "feedback_lr": 0.055,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.78,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 1.4,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.9,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1273": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.78,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 1.05,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.2,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1285": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.85,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.2,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1286": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1309": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.85,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1314": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.015,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1318": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.85,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.015,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1320": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.015,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.2,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1327": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.15,
        "in_winner_spec": 0.85,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.16,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.8,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.5,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1340": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.15,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.015,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.2,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1342": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.015,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1351": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1360": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 2.6,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1369": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.65,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1372": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1394": {
        "feedback_lr": 0.055,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.9,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.004,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.5,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.0,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1410": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.006,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1414": {
        "feedback_lr": 0.085,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.8,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.002,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1422": {
        "feedback_lr": 0.07,
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "hidden_adapt_jump": 0.0,
        "hidden_size": 1000,
        "in_err_ach": 0.0,
        "in_winner_spec": 0.94,
        "input_lr": 0.00022,
        "input_oja_beta": 11.0,
        "out_conflict_margin": 0.0,
        "out_d2_surround": 0.0,
        "out_lateral_inh": 0.0,
        "out_rival_ltd": 0.14,
        "out_spike_target": 1,
        "out_syn_beta": 0.0,
        "out_urgency_hold": 0.0,
        "output_lr": 0.013,
        "output_threshold": 0.165,
        "port_rec_thr_scale": 0.45,
        "port_split_frac": 0.0,
        "post_onset_hops": 2,
        "rec_apical_gain": 0.0,
        "rec_apical_sat": 0.0,
        "rec_err_apical": 2.6,
        "rec_err_recruit": 0.65,
        "rec_homeo_floor": 0.0,
        "rec_lateral_inh": 0.0,
        "rec_ne_boost": 0.0,
        "rec_oja_beta": 0.002,
        "rec_oja_idle_gamma": 1.0,
        "rec_signed_limit": 0.0,
        "rec_sqrt_k_scale": 0.0,
        "rec_surprise_boost": 0.35,
        "refractory_steps": 0,
        "rpe_min_floor": 0.001,
        "rpe_rival_tau": 0.11
    },
    "c1437": {
            "feedback_lr": 0.07,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.0,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.016,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.65,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1488": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.014,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.016,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.65,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1548": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.014,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.3,
            "rec_err_recruit": 0.65,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1600": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.15,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.014,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.65,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.2,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1605": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.15,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.012,
            "out_urgency_hold": 0.0,
            "output_lr": 0.014,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.65,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.2,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1674": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.15,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.012,
            "out_urgency_hold": 0.0,
            "output_lr": 0.014,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.2,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1677": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.15,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.16,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.25,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1709": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.25,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1723": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1729": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1778": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.18,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.95,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1782": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.21,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.013,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.05,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1774": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.0,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.013,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.2,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1794": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 7e-05,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.21,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.95,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1785": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.0,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.013,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.2,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1787": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.25,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1799": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.18,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.01,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.15,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1807": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 5.5e-05,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.21,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.95,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1802": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.0,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.013,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.2,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1804": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.25,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1825": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 4e-05,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.21,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.95,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1821": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 7e-05,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.0,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.21,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.15,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1820": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.0,
            "out_rival_ltd": 0.0,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.013,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.5,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 1.2,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.0,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1822": {
            "feedback_lr": 0.038,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.0,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.0,
            "out_urgency_hold": 0.0,
            "output_lr": 0.012,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.25,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    },
    "c1823": {
            "feedback_lr": 0.045,
            "ff_std_drop": 0.0,
            "ff_std_floor": 0.25,
            "hidden_adapt_jump": 0.0,
            "hidden_size": 500,
            "in_err_ach": 0.15,
            "in_winner_spec": 0.94,
            "input_lr": 0.0001,
            "input_oja_beta": 11.0,
            "out_conflict_margin": 0.0,
            "out_d2_surround": 0.02,
            "out_lateral_inh": 0.1,
            "out_rival_ltd": 0.14,
            "out_spike_target": 1,
            "out_syn_beta": 0.012,
            "out_urgency_hold": 0.0,
            "output_lr": 0.014,
            "output_threshold": 0.165,
            "port_rec_thr_scale": 0.45,
            "port_split_frac": 0.0,
            "post_onset_hops": 2,
            "rec_apical_gain": 0.0,
            "rec_apical_sat": 0.0,
            "rec_err_apical": 2.6,
            "rec_err_recruit": 0.55,
            "rec_homeo_floor": 0.0,
            "rec_lateral_inh": 0.0,
            "rec_ne_boost": 0.0,
            "rec_oja_beta": 0.004,
            "rec_oja_idle_gamma": 1.0,
            "rec_signed_limit": 0.85,
            "rec_sqrt_k_scale": 0.0,
            "rec_surprise_boost": 0.2,
            "refractory_steps": 0,
            "rpe_min_floor": 0.001,
            "rpe_rival_tau": 0.11
    }
}
PRESETS.update(_BUILTIN_PHASE2_PRESETS)
PRESET_BENCHMARKS.update({
    "c386": {
        "role": "【终极五生物特征默认总冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2834.4(+7.6) | E81-100 2779.8(+35.7) | Stable20 2315(+91/+1) | 5特征={rpe_rival_tau, out_rival_ltd, rec_err_apical, rec_sqrt_k_scale, out_urgency_hold}"
    },
    "c664": {
        "role": "【10->5二次消融树突侧抑五特征冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2834.9(+8.3) | E81-100 2778.3(+31.1) | Stable20 2319(+91) | 5特征={rpe_rival_tau, out_rival_ltd, rec_apical_gain, rec_lateral_inh, out_urgency_hold}"
    },
    "c688": {
        "role": "【10->5二次消融高晚期净增&零负场即时回环冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2834.6(+8.1) | E81-100 2783.9(+36.6) | Stable20 2287(+59/+1) | Late Acute +9:-0(+0.5/ep)"
    },
    "c355": {
        "role": "【五特征晚期回环净增+39.2冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2830.1(+2.9) | E81-100 2785.6(+39.2) | Stable20 2314(+83) | 5特征={rpe_rival_tau, out_rival_ltd, rec_err_apical, hidden_adapt_jump, out_d2_surround}"
    },
    "c700": {
        "role": "【五特征高稳态抗冲刷冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2830.3(+3.1) | E81-100 2781.2(+34.9) | Stable20 2318(+87) | Noise15 2627(+23)"
    },
    "c362": {
        "role": "【五特征早期净增+8.4&闲置Oja保护冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2835.0(+8.4) | E81-100 2782.0(+34.7) | Stable20 2310(+82) | 5特征={rpe_rival_tau, out_rival_ltd, rec_err_apical, rec_oja_idle_gamma, out_urgency_hold}"
    },
    "c663": {
        "role": "【五特征闲置Oja稳态2317冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2830.4(+3.9) | E81-100 2775.9(+28.6) | Stable20 2317(+89) | Occ8x8 2281(+12)"
    },
    "c348": {
        "role": "【五特征全能吸引盆&被动测试87.76%纪录 Bio#=5 DualPass】H=500, P=3000: E1-30 2833.0(+5.8) | E81-100 2781.1(+34.8) | Stable20 2292(+61) | Noise15 2639(+35) | Occ8x8 2283(+47) | Test 8776/8587"
    },
    "c351": {
        "role": "【五特征8x8遮挡吸引盆2305冠军 Bio#=5 DualPass】H=500, P=3000: E1-30 2831.6(+3.3) | E81-100 2776.6(+11.8) | Stable20 2286(+17/+1) | Noise15 2656(+36) | Occ8x8 2305(+42)"
    },
    "c416": {
        "role": "【5->10扩增阶梯：六特征总冠军 Bio#=6 DualPass】H=500, P=3000: E1-30 2833.7(+7.1) | E81-100 2789.3(+42.0) | Stable20 2334(+106)"
    },
    "c459": {
        "role": "【5->10扩增阶梯：七特征破2800晚期记忆总冠 Bio#=7 DualPass】H=500, P=3000: E1-30 2833.3(+6.4) | E81-100 2800.6(+56.4) | Stable20 2349(+125) | Acute +34:-7 | Occ8x8 2298(+47)"
    },
    "c501": {
        "role": "【5->10扩增阶梯：八特征综合总冠 Bio#=8 DualPass】H=500, P=3000: E1-30 2833.1(+6.5) | E81-100 2780.4(+33.1) | Stable20 2336(+108/+2) | Acute +44:-5 | Occ8x8 2307(+38)"
    },
    "c519": {
        "role": "【5->10扩增阶梯：八特征加噪召回2679全场纪录 Bio#=8 DualPass】H=500, P=3000: E81-100 2779.6(+32.2) | Stable20 2309(+81/+2) | Noise15 2679(+51) | Test 8735"
    },
    "c533": {
        "role": "【5->10扩增阶梯：九特征破2800.9晚期记忆总冠 Bio#=9 DualPass】H=500, P=3000: E1-30 2835.6(+7.2) | E81-100 2800.9(+39.9) | Stable20 2359(+123/+4) | Acute +55:-12"
    },
    "c558": {
        "role": "【5->10扩增阶梯：九特征遮挡召回2312(+61)全场纪录 Bio#=9 DualPass】H=500, P=3000: E81-100 2780.3(+36.1) | Acute +47:-6 | Occ8x8 2312(+61)"
    },
    "c583": {
        "role": "【5->10扩增顶峰：十特征全场最高分&稳态2374(+138)总冠 Bio#=10 DualPass】H=500, P=3000: E1-30 2831.3(+2.9) | E81-100 2799.2(+38.0) | Stable20 2374(+138/+4) | Acute +97:-7(+4.5/ep)"
    },
    "c569": {
        "role": "【5->10扩增顶峰：十特征有符号抑制回环冠军 Bio#=10 DualPass】H=500, P=3000: E1-30 2835.1(+6.8) | E81-100 2792.7(+31.6) | Stable20 2339(+103/+8) | Acute +79:-8(+3.5/ep)"
    },
    "c609": {
        "role": "【5->10扩增顶峰：十特征即时回环+110:-13(+4.8/ep)纪录 Bio#=10 DualPass】H=500, P=3000: E81-100 2785.3(+24.2) | Stable20 2332(+96/+1) | Acute +110:-13(+4.8/ep)"
    },
    "c110": {
        "role": "【前期18特征未消融参照冠军 Bio#=18 DualPass】H=500, P=3000: E1-30 2814.2(+3.5) | E81-100 2757.0(+53.0) | Stable20 2248(+124/+4) | Acute +98:-27(+3.5/ep)"
    },
    "c001": {
        "role": "【第二阶段高负载起点基线 (n666 @ P=3000, Bio#=15)】H=500, P=3000: E1-30 2724.9(+2.1) | E81-100 2672.7(+8.5) | Stable20 2156(+8)"
    },
    "c1018": {
        "role": "【第一轮H=500五生物特征收官冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9425.3/8736.0(+689.4, GapExp=+54.5%) | Stable20 8049/5549/5824(+2225, StGapExp=+53.3%) | H2:+438 | Test 9140/8720"
    },
    "c1040": {
        "role": "【第一轮H=500五生物特征双极性冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9422.5/8736.0(+686.5, GapExp=+54.3%) | Stable20 7910/4351/5824 | Test 9160/8720"
    },
    "c1059": {
        "role": "【终极五生物特征急性回环增容+54.5%&多跳冠军 Bio#=5 零降OFF】H=500, P=10000: E1-30 9182.3/8976.9(+205.4) | E81-100 9398.2/8736.0(+662.3, GapExp=+52.4%) | Stable20 7769/3412/5824(StAcRel=+127.7%) | Acute +3313.1/ep(AcRel=+54.5%) | H2:+637 | Test 9101/8720"
    },
    "c1056": {
        "role": "【终极五生物特征早窗净增+209.5均衡冠军 Bio#=5 零降OFF】H=500, P=10000: E1-30 9186.4/8976.9(+209.5) | E81-100 9410.3/8736.0(+674.4, GapExp=+53.4%) | Acute +2975.5/ep(+46.2%) | H2:+541 | Test 9143/8720"
    },
    "c1054": {
        "role": "【终极五生物特征第2跳因果+713峰值冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9368.8/8736.0(+632.8, GapExp=+50.1%) | Acute +3049.2/ep(+48.2%) | H2:+713(959) | Test 9098/8720"
    },
    "c744": {
        "role": "【首阶段五生物特征稳态RelExp+40.0%冠军 Bio#=5 零降OFF】H=500, P=10000: E1-30 9069.4/8931.1(+138.3) | E81-100 9372.0/8727.9(+644.2, GapExp=+50.6%) | Stable20 7920/4939/5659(+2261, StRel=+40.0%, StGap=+52.1%, StAcRel=+60.4%) | Test 9068/8686"
    },
    "c736": {
        "role": "【首阶段五生物特征晚窗9374.5冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9374.5/8727.9(+646.7, GapExp=+50.8%) | Stable20 7803/4938/5659(+2144, StAcRel=+58.0%)"
    },
    "c710": {
        "role": "【首阶段五生物特征低底噪RPE门控冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9359.9/8721.1(+638.8, GapExp=+50.0%) | Stable20 7846/4733/5678(+2168, StGap=+50.2%, StAcRel=+65.8%) | Test 9064/8740"
    },
    "c703": {
        "role": "【第二阶段高负载P=10000首发驻留2跳+门控BTSP起点锚点 Bio#=5】H=500, P=10000: E81-100 9359.9/8727.9(+632.0, GapExp=+49.7%) | Stable20 7846/4733/5659(+2187, StGap=+50.4%, StAcRel=+65.8%)"
    },
    "c755": {
        "role": "【5->10呼吸阶梯：六特征惊喜巩固分支 Bio#=6】H=500, P=10000: E81-100 9366.1/8727.9(+638.3, GapExp=+50.2%) | Stable20 7986/5110/5659(+2327, StRel=+41.1%, StGap=+53.6%)"
    },
    "c757": {
        "role": "【5->10呼吸阶梯：六特征引入纹状体D2环绕抑制破局 Bio#=6】H=500, P=10000: E81-100 9491.0/8736.0(+755.0, GapExp=+59.7%) | Stable20 8221/5769/5824(+2397, StGap=+57.4%) | Test 9189/8720"
    },
    "c780": {
        "role": "【5->10呼吸阶梯：六特征晚窗9533.5冠军 Bio#=6】H=500, P=10000: E81-100 9533.5/8736.0(+797.5, GapExp=+63.1%) | Stable20 8169/5586/5824(+2345, StGap=+56.1%)"
    },
    "c786": {
        "role": "【5->10呼吸阶梯：六特征多跳均衡冠军 Bio#=6】H=500, P=10000: E81-100 9524.5/8736.0(+788.6, GapExp=+62.4%) | Stable20 8219/5685/5824(+2395, StGap=+57.4%) | H2:+534"
    },
    "c788": {
        "role": "【5->10呼吸阶梯：六特征稳态StRel+45.6%&测试91.94%冠军 Bio#=6】H=500, P=10000: E81-100 9472.5/8713.5(+759.0, GapExp=+59.0%) | Stable20 8184/5554/5621(+2563, StRel=+45.6%, StGap=+58.5%) | Test 9194/8719"
    },
    "c795": {
        "role": "【5->10呼吸阶梯：七特征蓝斑核NE增益分支 Bio#=7】H=500, P=10000: E81-100 9556.0/8736.0(+820.1, GapExp=+64.9%) | Stable20 8264/5702/5824(+2440, StGap=+58.4%)"
    },
    "c810": {
        "role": "【5->10呼吸阶梯：七特征被动测试92.07%全场最高纪录 Bio#=7】H=500, P=10000: E1-30 9229.9/8942.9(+287.0) | E81-100 9499.0/8713.5(+785.5, GapExp=+61.1%) | Stable20 8120/5142/5621(+2499, StRel=+44.5%) | Test 9207/8719"
    },
    "c818": {
        "role": "【5->10呼吸阶梯：七特征晚窗9566.7总冠军 Bio#=7】H=500, P=10000: E81-100 9566.7/8736.0(+830.8, GapExp=+65.7%) | Stable20 8367/5521/5824(+2543, StGap=+60.9%, StAcRel=+51.5%) | Test 9180/8720"
    },
    "c822": {
        "role": "【5->10呼吸阶梯：七特征稳态StRel+46.0%&二跳+595冠军 Bio#=7】H=500, P=10000: E81-100 9514.0/8713.5(+800.6, GapExp=+62.2%) | Stable20 8209/5438/5621(+2588, StRel=+46.0%, StGap=+59.1%) | H2:+595"
    },
    "c863": {
        "role": "【第一轮H=500八特征缺口攻克+66.5%冠军 Bio#=8】H=500, P=10000: E81-100 9566.3/8706.2(+860.1, GapExp=+66.5%) | Stable20 8341/5448/5686(+2655, StGap=+61.5%)"
    },
    "c870": {
        "role": "【5->10呼吸阶梯：八特征第2跳因果+688冠军 Bio#=8】H=500, P=10000: E81-100 9501.5/8622.2(+879.2, GapExp=+63.8%) | H2:+688(925)"
    },
    "c872": {
        "role": "【5->10呼吸阶梯：八特征稳态8369(+2683, StRel=+47.2%)冠军 Bio#=8】H=500, P=10000: E81-100 9549.2/8706.2(+843.0, GapExp=+65.2%) | Stable20 8369/5440/5686(+2683, StRel=+47.2%, StGap=+62.2%, StAcRel=+53.8%)"
    },
    "c878": {
        "role": "【5->10呼吸阶梯：八特征晚窗净增+902.0&急性+30.3%冠军 Bio#=8】H=500, P=10000: E81-100 9543.9/8641.8(+902.0, RelExp=+10.4%, GapExp=+66.4%) | Acute +2221.3/ep(AcRel=+30.3%)"
    },
    "c885": {
        "role": "【5->10呼吸阶梯：九特征NE+惊喜合流冠军 Bio#=9】H=500, P=10000: E81-100 9548.4/8736.0(+812.5, GapExp=+64.3%) | Test 9190/8720"
    },
    "c899": {
        "role": "【5->10呼吸阶梯：九特征缺口攻克+66.5%冠军 Bio#=9】H=500, P=10000: E81-100 9566.3/8706.2(+860.1, GapExp=+66.5%) | Stable20 8341/5448/5686(+2655, StRel=+46.7%, StGap=+61.5%)"
    },
    "c908": {
        "role": "【5->10呼吸阶梯：九特征稳态8369(+2683)冠军 Bio#=9】H=500, P=10000: E81-100 9549.2/8706.2(+843.0, GapExp=+65.2%) | Stable20 8369/5440/5686(+2683, StRel=+47.2%, StGap=+62.2%)"
    },
    "c942": {
        "role": "【5->10呼吸顶峰：十特征缺口攻克+66.5%总冠军 Bio#=10】H=500, P=10000: E81-100 9566.3/8706.2(+860.1, GapExp=+66.5%) | Stable20 8341/5448/5686(+2655, StRel=+46.7%, StGap=+61.5%) | Test 9177/8735"
    },
    "c951": {
        "role": "【5->10呼吸顶峰：十特征稳态8369(+2683, StGap=+62.2%)总冠军 Bio#=10】H=500, P=10000: E81-100 9549.2/8706.2(+843.0, GapExp=+65.2%) | Stable20 8369/5440/5686(+2683, StRel=+47.2%, StGap=+62.2%, StAcRel=+53.8%)"
    },
    "c958": {
        "role": "【5->10呼吸顶峰：十特征被动测试92.02%冠军 Bio#=10】H=500, P=10000: E81-100 9494.6/8706.2(+788.4, GapExp=+60.9%) | Test 9202/8735"
    },
    "c965": {
        "role": "【5->10呼吸顶峰：十特征净增+902.0&急性+30.3%峰值冠军 Bio#=10】H=500, P=10000: E81-100 9543.9/8641.8(+902.0, RelExp=+10.4%, GapExp=+66.4%) | Acute +2221.3/ep(AcRel=+30.3%)"
    },
    "c1107": {
        "role": "【终极五生物特征全负载默认总冠军 Bio#=5 零降OFF & PeakON=100.00%满分记忆】H=1000, P=10000: PeakON 10000/10000(100.00%) | E1-30 9752.4/9592.4(+160.0) | E81-100 9996.1/9116.0(+880.1, GapExp=+99.56%) | Stable20 9932/8823/7096(+2836, StRel=+40.0%, StGapExp=+97.66%) | Test 9332/8958 | 跨负载P=3k Gap=+100.0%, P=20k Gap=+85.4%(lr调配+89.9%), P=30k Gap=+72.8%(lr调配+79.7%), P=60k全量MNIST Gap=+58.8%(lr调配+65.0%) | 5特征={rpe_rival_tau, out_rival_ltd, in_winner_spec, rec_err_apical, rec_signed_limit}"
    },
    "c1410": {
        "role": "【10->5逐级消融收官五生物特征稳态&缺口冠军 Bio#=5 零降OFF】H=1000, P=10000: E81-100 9997.2/9138.4(+858.9, GapExp=+99.68%) | Stable20 9953/8835/7119(+2834, StRel=+39.8%, StGapExp=+98.37%) | H2:+138 | Noise15 6469 | Test 9306/8923 | 5特征={rpe_rival_tau, out_rival_ltd, in_winner_spec, rec_err_apical, rec_surprise_boost}"
    },
    "c1422": {
        "role": "【10->5消融收官五生物特征均衡高敏招募亚军 Bio#=5 零降OFF】H=1000, P=10000: E81-100 9996.3/9138.4(+857.9, GapExp=+99.57%) | Stable20 9942/8751/7119(StGapExp=+97.99%) | Test 9333/8923"
    },
    "c1414": {
        "role": "【10->5消融收官五生物特征抗噪&被动测试93.46%冠军 Bio#=5 零降OFF】H=1000, P=10000: E81-100 9993.9/9138.4(GapExp=+99.29%) | Noise15 6853 | Test 9346/8923"
    },
    "c1394": {
        "role": "【五生物特征双极性稳态9936精炼冠军 Bio#=5 零降OFF】H=1000, P=10000: E1-30 9754.1/9592.4(+161.7) | E81-100 9996.0/9116.0(GapExp=+99.55%) | Stable20 9936/8811/7096(+2840, StRel=+40.0%, StGapExp=+97.80%) | Test 9305/8958"
    },
    "c1369": {
        "role": "【10->5留一法消融落锁五生物特征双极性锚点 Bio#=5】H=1000, P=10000: E1-30 9739.1/9601.3(+137.7) | E81-100 9995.4/9138.4(GapExp=+99.47%) | Stable20 9920/8770/7119(StGapExp=+97.22%) | Test 9308/8923"
    },
    "c1372": {
        "role": "【10->5留一法消融落锁五生物特征惊喜巩固锚点 Bio#=5】H=1000, P=10000: E81-100 9994.8/9138.4(GapExp=+99.40%) | Stable20 9931/8830/7119(StGapExp=+97.60%) | Noise15 6537 | Test 9323/8923"
    },
    "c1089": {
        "role": "【首阶段五生物特征被动测试93.61%冠军 Bio#=5 零降OFF】H=1000, P=10000: E1-30 9767.4/9592.4(+175.0) | E81-100 9994.3/9116.0(GapExp=+99.36%) | Stable20 9906/7096 | Test 9361/8958"
    },
    "c1066": {
        "role": "【固定H=500五生物特征防坍缩破局锚点 Bio#=5 零降OFF】H=500, P=10000: E81-100 9846.1/8987.0(+859.1, GapExp=+84.81%) | Stable20 9072/6861(+2211, StGapExp=+70.44%) | Test 9209/8856"
    },
    "c1141": {
        "role": "【第二轮5->10呼吸：六特征树突增益GapExp+99.80%冠军 Bio#=6】H=1000, P=10000: E81-100 9998.3/9138.4(+859.9, GapExp=+99.80%) | Stable20 9967/7119(StGapExp=+98.85%)"
    },
    "c1145": {
        "role": "【第二轮5->10呼吸：六特征稳态9977&抗噪跃升冠军 Bio#=6】H=1000, P=10000: E81-100 9998.1/9116.0(GapExp=+99.79%) | Stable20 9977/7096(+2881, StRel=+40.6%, StGapExp=+99.21%) | Noise15 7210"
    },
    "c1147": {
        "role": "【第二轮5->10呼吸：六特征被动测试93.65%冠军 Bio#=6】H=1000, P=10000: E81-100 9996.4/9130.6(GapExp=+99.59%) | Test 9365/8931"
    },
    "c1174": {
        "role": "【第二轮5->10呼吸：七特征侧向抑制GapExp+99.83%冠军 Bio#=7】H=1000, P=10000: E81-100 9998.5/9116.0(+882.5, GapExp=+99.83%) | Stable20 9972/7096(StGapExp=+99.04%) | Acute +19374:-11"
    },
    "c1179": {
        "role": "【第二轮5->10呼吸：七特征被动测试93.67%冠军 Bio#=7】H=1000, P=10000: E81-100 9995.7/9103.8(GapExp=+99.52%) | Test 9367/8920"
    },
    "c1194": {
        "role": "【第二轮5->10呼吸：七特征早窗净增+201.7冠军 Bio#=7】H=1000, P=10000: E1-30 9796.5/9594.7(+201.7, EarlyGap=+49.8%) | E81-100 9996.4/9104.2(GapExp=+99.60%)"
    },
    "c1211": {
        "role": "【全场最高容量天花板总冠军 Bio#=8 99.992%近满分记忆 & P=60000全量MNIST总冠军】H=1000, P=10000: PeakON 10000/10000 | E81-100 9999.2/9124.2(+875.0, GapExp=+99.91%) | Stable20 9984/8823/7118(+2866, StGapExp=+99.44%) | Acute +19958:-7 | 跨负载P=20k 19877.2/17761.1(Gap=+94.5%, St20=18951), P=30k 29323.5/26499.0(Gap=+80.7%, 被动测试峰值9509=95.09%), P=60k全量MNIST 57420.1/51943.1(+5477.0/ep, Gap=+68.0%, St20=51644/36008[+15636, StRel=+43.4%, StGap=+65.2%], Test=9481/8544)"
    },
    "c1225": {
        "role": "【第二轮5->10呼吸：八特征早窗缺口突破+50.9%冠军 Bio#=8】H=1000, P=10000: E1-30 9795.2/9582.8(+212.4, EarlyGap=+50.9%) | E81-100 9995.2/9072.8(GapExp=+99.48%)"
    },
    "c1234": {
        "role": "【第二轮5->10呼吸：八特征早晚双高均衡冠军 Bio#=8】H=1000, P=10000: E1-30 9794.0/9582.8(+211.2, EarlyGap=+50.6%) | E81-100 9997.9/9072.8(GapExp=+99.77%) | Stable20 9964/7001"
    },
    "c1273": {
        "role": "【第二轮5->10呼吸：九特征早窗缺口+52.6%全场最高速记忆冠军 Bio#=9】H=1000, P=10000: E1-30 9802.4/9583.0(+219.4, EarlyGap=+52.6%) | E81-100 9993.6/9068.9(GapExp=+99.31%)"
    },
    "c1285": {
        "role": "【第二轮5->10呼吸：九特征被动测试93.70%&稳态+2970冠军 Bio#=9】H=1000, P=10000: E81-100 9995.8/9069.5(+926.2, GapExp=+99.55%) | Stable20 9939/6969(+2970, StRel=+42.6%) | Test 9370/8885"
    },
    "c1286": {
        "role": "【第二轮5->10呼吸：九特征胆碱能门控GapExp+99.88%&抗噪7300总冠军 Bio#=9】H=1000, P=10000: E81-100 9998.9/9088.9(+910.0, RelExp=+10.0%, GapExp=+99.88%) | Stable20 9979/7020(+2959, StRel=+42.1%, StGapExp=+99.29%) | Noise15 7300 | Test 9350/8958"
    },
    "c1309": {
        "role": "【第二轮5->10顶峰：十特征被动测试93.70%冠军 Bio#=10】H=1000, P=10000: E81-100 9995.9/9069.5(+926.4, GapExp=+99.56%) | Stable20 9933/6969(+2964, StRel=+42.5%) | Test 9370/8885"
    },
    "c1314": {
        "role": "【第二轮5->10顶峰：十特征总冠军 Bio#=10 急性不对称3338:1 & GapExp+99.87%】H=1000, P=10000: E81-100 9998.8/9076.7(+922.1, RelExp=+10.2%, GapExp=+99.87%) | Stable20 9976/8800/7117(+2859, StGapExp=+99.17%) | Acute +20026:-6(+1001.0/ep) | Test 9343/8882"
    },
    "c1318": {
        "role": "【第二轮5->10顶峰：十特征稳态净增+2990(StRel+43.0%)全场最高纪录 Bio#=10】H=1000, P=10000: E81-100 9997.2/9078.0(+919.1, GapExp=+99.69%) | Stable20 9946/6956(+2990, StRel=+43.0%, StGapExp=+98.23%) | Test 9363/8833"
    },
    "c1320": {
        "role": "【第二轮5->10顶峰：十特征突触惯性高OFF基线冠军 Bio#=10】H=1000, P=10000: E81-100 9998.2/9094.0(GapExp=+99.80%) | Stable20 9966/7121(StGapExp=+98.82%)"
    },
    "c1327": {
        "role": "【第二轮5->10顶峰：十特征晚窗净增+928.0冠军 Bio#=10】H=1000, P=10000: E81-100 9997.5/9069.5(+928.0, RelExp=+10.2%, GapExp=+99.73%) | Stable20 9953/6969(+2984, StRel=+42.8%)"
    },
    "c1340": {
        "role": "【10->5逐级消融阶梯：10->9移除in_err_ach无损压缩冠军 Bio#=9】H=1000, P=10000: E81-100 9998.6/9127.3(GapExp=+99.84%) | Stable20 9975/7106(StGapExp=+99.14%)"
    },
    "c1342": {
        "role": "【10->5逐级消融阶梯：9->8移除out_lateral_inh无损压缩冠军 Bio#=8】H=1000, P=10000: E81-100 9998.4/9134.9(GapExp=+99.82%) | Stable20 9968/7241(StGapExp=+98.84%)"
    },
    "c1351": {
        "role": "【10->5逐级消融阶梯：8->7移除hidden_adapt_jump无损压缩冠军 Bio#=7】H=1000, P=10000: E81-100 9998.6/9138.4(GapExp=+99.84%) | Stable20 9973/7119(StGapExp=+99.06%) | Test 9353/8923"
    },
    "c1360": {
        "role": "【10->5逐级消融阶梯：7->6移除rec_surprise_boost无损压缩冠军 Bio#=6】H=1000, P=10000: E81-100 9996.6/9138.4(GapExp=+99.61%) | Stable20 9938/7119(StGapExp=+97.85%) | Noise15 7186"
    },
    "c1437": {
        "role": "【第三轮H=500锁定阶段1：五特征基座冠军 Bio#=5 零降OFF】H=500, P=10000: E81-100 9884.9/9070.5(+814.4, GapExp=+87.62%) | Stable20 9185/7338(+1847) | Test 9246/8892"
    },
    "c1488": {
        "role": "【第三轮H=500呼吸5->6：六特征引入in_winner_spec跃升冠军 Bio#=6 零降OFF】H=500, P=10000: E81-100 9952.0/9132.9(+819.1, GapExp=+94.47%) | Stable20 9538/7431(+2107, StGapExp=+82.02%) | Test 9238/8880"
    },
    "c1548": {
        "role": "【第三轮H=500呼吸6->7：500神经元P=10000全场最高容量峰值冠军 Bio#=7 零降OFF】H=500, P=10000: PeakON 9973 | E81-100 9960.4/9160.7(+799.7, GapExp=+95.28%) | Stable20 9596/7603(+1993, StGapExp=+83.15%) | Test 9235/8958"
    },
    "c1600": {
        "role": "【第三轮H=500呼吸7->8：八特征惊喜巩固GapExp+95.03%冠军 Bio#=8 零降OFF】H=500, P=10000: E81-100 9956.0/9112.9(+843.0, GapExp=+95.03%) | Stable20 9557/7550(+2007, StGapExp=+81.92%)"
    },
    "c1605": {
        "role": "【第三轮H=500呼吸8->9：九特征突触滤波稳态9573(+2020)冠军 Bio#=9 零降OFF】H=500, P=10000: E81-100 9954.8/9127.9(+826.9, GapExp=+94.81%) | Stable20 9573/7553(+2020, StGapExp=+82.55%) | Test 9290/8942"
    },
    "c1674": {
        "role": "【第三轮H=500呼吸9->10顶峰：十特征稀疏招募GapExp+95.13%&稳态净增+2048总冠军 Bio#=10 零降OFF】H=500, P=10000: E81-100 9957.0/9116.0(+841.0, GapExp=+95.13%) | Stable20 9554/7506(+2048, StGapExp=+82.12%) | Test 9268/8863"
    },
    "c1677": {
        "role": "【第三轮H=500呼吸9->10顶峰：十特征稳态9583冠军 Bio#=10 零降OFF】H=500, P=10000: E1-30 9498.9/9338.1(+160.8) | E81-100 9954.5/9146.1(GapExp=+94.68%) | Stable20 9583/7709 | Test 9262/8915"
    },
    "c1709": {
        "role": "【第三轮H=500留一消融10->8：八特征无损压缩冠军 Bio#=8 零降OFF】H=500, P=10000: E81-100 9955.4/9174.5(GapExp=+94.59%) | Stable20 9584/7802(StGapExp=+81.07%) | Test 9226/8968"
    },
    "c1723": {
        "role": "【第三轮H=500留一消融10->6：六特征高OFF压缩桥接冠军 Bio#=6 零降OFF】H=500, P=10000: E81-100 9943.5/9165.5(GapExp=+93.23%) | Stable20 9513/7722(StGapExp=+78.62%) | Test 9242/8963"
    },
    "c1729": {
        "role": "【第三轮H=500留一消融10->5：五特征落锁锚点 Bio#=5 零降OFF】H=500, P=10000: E81-100 9899.5/9182.5(GapExp=+87.71%) | Stable20 9353/7658 | Test 9295/8975"
    },
    "c1778": {
        "role": "【终极H=500(500神经元)五生物特征总冠军 Bio#=5 零降OFF(OFF反升至92.05%)】H=500, P=10000(P/H=20): PeakON 9954 | E1-30 9532.1/9367.3(+164.8) | E81-100 9944.3/9204.5(+739.8, GapExp=+93.00%) | Stable20 9528/6551/7773(+1755, StGapExp=+78.81%) | Acute +44905:-274(+2231.6/ep) | Test 9346/8966 | 5特征={rpe_rival_tau, out_rival_ltd, in_winner_spec, rec_err_apical, rec_signed_limit}"
    },
    "c1782": {
        "role": "【终极H=500(500神经元)五生物特征晚窗9944.4&峰值9973并列总冠军 Bio#=5 零降OFF】H=500, P=10000(P/H=20): PeakON 9973 | E81-100 9944.4/9202.1(+742.2, GapExp=+93.03%) | Stable20 9453/7694(+1759) | Occ8x8 7015 | Test 9290/8995"
    },
    "c1774": {
        "role": "【终极H=500(500神经元)五生物特征D2环绕高净增+865.1/+2047冠军 Bio#=5 零降OFF】H=500, P=10000: E1-30 9598.7/9242.1(+356.6) | E81-100 9922.4/9057.2(+865.1, RelExp=+9.55%, GapExp=+91.76%) | Stable20 9438/7391(+2047, StRel=+27.70%) | Test 9288/8876"
    },
    "c1794": {
        "role": "【H=500超高负载P=20000(P/H=40)五特征晚窗19584.6冠军 Bio#=5 零降OFF】H=500, P=20000: PeakON 19638 | E81-100 19584.6/18119.7(+1464.9, GapExp=+77.91%) | Stable20 17963/15107(+2856) | Test 9404/8955"
    },
    "c1785": {
        "role": "【H=500超高负载P=20000(P/H=40)五特征稳态净增+4050冠军 Bio#=5】H=500, P=20000: E81-100 19448.3/17720.8(+1727.5, RelExp=+9.75%) | Stable20 17821/13771(+4050, StRel=+29.41%) | H2:+1004"
    },
    "c1787": {
        "role": "【H=500超高负载P=20000(P/H=40)八特征稳态18172总冠军 Bio#=8】H=500, P=20000: E81-100 19539.3/17933.0(+1606.3, GapExp=+77.71%) | Stable20 18172/14699(+3473, StGapExp=+65.52%)"
    },
    "c1799": {
        "role": "【H=500超高负载P=20000(P/H=40)五特征被动测试94.54%冠军 Bio#=5】H=500, P=20000: E81-100 19479.5/18022.7 | Noise15 14074 | Occ8x8 14061 | Test 9454/8944"
    },
    "c1807": {
        "role": "【H=500超高负载P=30000(P/H=60)五特征总冠军&被动测试破95.11%纪录 Bio#=5 零降OFF】H=500, P=30000: PeakON 29199 | E81-100 29119.2/26977.0(+2142.2, GapExp=+70.86%) | Stable20 26501/22003(+4498) | Test 9511/8949(95.11%!)"
    },
    "c1802": {
        "role": "【H=500超高负载P=30000(P/H=60)五特征稳态净增+5905冠军 Bio#=5】H=500, P=30000: E81-100 28747.0/26401.7(+2345.3) | Stable20 25978/20073(+5905, StRel=+29.42%) | H2:+1471"
    },
    "c1804": {
        "role": "【H=500超高负载P=30000(P/H=60)八特征稳态26601总冠军 Bio#=8】H=500, P=30000: E81-100 28995.5/26739.0(+2256.5) | Stable20 26601/21933(+4668)"
    },
    "c1825": {
        "role": "【H=500全量MNIST P=60000(P/H=120!)五特征晚窗57510.3总冠军(超越H=1000 c1211!) Bio#=5 零降OFF】H=500, P=60000: PeakON 57638 | E81-100 57510.3/53495.1(+4015.2, GapExp=+61.73%) | Stable20 52348/43627(+8721) | H2:+2360 | Test 9490/8963"
    },
    "c1821": {
        "role": "【H=500全量MNIST P=60000(P/H=120!)五特征被动测试95.17%全场最高纪录&抗噪52404总冠军 Bio#=5】H=500, P=60000: PeakON 57611 | E81-100 57460.2/53314.3(+4145.9, GapExp=+62.01%) | Stable20 51953/42946(+9007) | Noise15 52404(+192) | Occ8x8 43438 | Test 9517/8909(95.17%!)"
    },
    "c1820": {
        "role": "【H=500全量MNIST P=60000(P/H=120!)五特征稳态净增+13480&二跳+3603冠军 Bio#=5】H=500, P=60000: E81-100 56699.2/52205.4(+4493.8) | Stable20 51029/37549(+13480, StRel=+35.90%, StGapExp=+60.04%) | H2:+3603(4775) | Acute +502863:-10410(+24622.7/ep)"
    },
    "c1822": {
        "role": "【H=500全量MNIST P=60000(P/H=120!)八特征稳态52486全场绝对最高纪录 Bio#=8】H=500, P=60000: E81-100 57239.1/52948.7(+4290.4) | Stable20 52486/42042(+10444, StRel=+24.84%, StGapExp=+58.16%) | H2:+3098 | Noise15 51587"
    },
    "c1823": {
        "role": "【H=500全量MNIST P=60000(P/H=120!)十特征晚窗净增+4977.9&GapExp+63.14%冠军 Bio#=10】H=500, P=60000: E81-100 57094.0/52116.1(+4977.9, RelExp=+9.55%, GapExp=+63.14%) | Stable20 51634/40143(+11491, StRel=+28.63%)"
    }
})

MODEL_PARAMS = {'seed': 3407,
 'split_seed': 2026,
 'train_size': 10000,
 'epochs': 100,
 'batch_size': 1,
 'cpu_threads': 1,
 'num_workers': 0,
 'hidden_dims': [500],
 'num_steps': 8,
 'input_scale': 1.5,
 'init_weight_scale': 5.0,
 'scale_linear_by_sqrt_fan_in': True,
 'input_encoding': 'rate',
 'eval_input_encoding': 'rate',
 'lif_decays': [0.9, 0.9299999999999999],
 'lif_thresholds': [0.6, 0.15],
 'output_noise_std': 0.0,
 'readout_temperature': 1.0,
 'time_step_ms': 1.0,
 'rstdp_tau_pre_ms': 3,
 'rstdp_tau_elig_ms': 200,
 'rstdp_weight_min': -1.0,
 'rstdp_weight_max': 1.0,
 'lrs': [0.0005, 0.04875],
 'recurrent_lr': 0.0057220458984375,
 'oja_betas': [11.0, 6.103515625e-05],
 'recurrent_oja_beta': 6.0,
 'norm_modes': ['oja', 'oja'],
 'l2_targets': [5.0, 5.0],
 'l1_budget_multipliers': [1.0, 1.0],
 'l1_strength': 0.2,
 'max_norm_log_step': 0.1,
 'activity_ema_beta': 0.99,
 'homeo_activity_targets': [0.5],
 'homeo_lr': 0.001,
 'max_homeo_log_step': 0.01,
 'hybrid_budget_cap_multiplier': 1.5,
 'hebb_a_plus': 1.0,
 'hebb_a_minus': 0.0,
 'global_reward_pos': 1.0,
 'global_reward_neg': 1.0,
 'correct_class_boost_on_error': 3.0,
 'recurrent_init_scale': 1.0,
 'recurrent_allow_self_connections': False,
 'recurrent_scale_by_sqrt_fan_in': True,
 'k_wta_sparsities': [0.0390625],
 'kwta_count_mode': 'floor',
 'kwta_reset_suppressed': True,
 'hidden_refractory_steps': 4,
 'recurrent_forward_enabled': True,
 'adaptive_sparsity_by_train_acc': False,
 'min_k_wta_sparsities': [0.0390625],
 'sparsity_patience_epochs': 1,
 'sparsity_compress_factor': 0.95,
 'sparsity_recovery_epochs': 80,
 'train_acc_improve_tol': 1e-06,
 'monitor_hebb_balance': False,
 'forward_backend': 'script'}

LR_POLICY = {'kind': 'fixed',
 'profile': 'shared_hidden_logspace',
 'b_ratio': 2.244046407490332,
 'b_permutation_seed': 3407}

REFERENCE_E0 = 'b09f4a4ef965a636b51f16bd796c1dfb27623fe090cc00a0a740261876b72419'

REFERENCE_MULTIPLIERS = 'b3bcfa0624020928aca5412b9bc5defdbaf8f6b6bf7bbecf1b67dcc57c741791'

REFERENCE_E0_1000 = '8e8f14619a631135e76e12703ea0d2f47a5561f2f320a24139ed39c249696247'
REFERENCE_MULTIPLIERS_1000 = '56d7fab7a7cecd50e94ab2c290dfd6472b3861afa82652eb3a19202307805f5b'
REFERENCE_E0_750 = 'bc3d300dc6a1d39e9961b334f5bd2e585eb5174d4bd0e410c18933a5b803663e'
REFERENCE_MULTIPLIERS_750 = '4beee2f813e2a0bc3f8f08163e65e2c1b80f4f10022f208b2802546dab42f04d'

REFERENCE_DATA_1000 = {'indices_sha256': 'b55fcbaeaa4457ed76e39a94197a8c602fe9d1686a7dc80148a3388d00d11f78',
 'labels_sha256': 'fcf4e9f80b660e04143e70f9ab97508032776e8fbb98c8c084f9c3dbd905fb2b',
 'train_pixels_sha256': 'd6d715179a53003c5bec90d116113b52fb63fa1609c50c7f047e9a00fefa7d25',
 'test_pixels_sha256': '6d87418db22cc8025d05968bec9bd5c3932904b23485740db143a061a2c9d161',
 'test_labels_sha256': '2fd8de6bdb8d11780b4b96dc57847bcfe6953f7c32aa48bfcd8237c3b7847243'}

if DISCOVERED_PRESETS_PATH.is_file():
    try:
        _extra_presets = json.loads(DISCOVERED_PRESETS_PATH.read_text(encoding='utf-8'))
        if isinstance(_extra_presets, dict):
            for _k, _v in _extra_presets.items():
                if isinstance(_v, dict) and _k not in PRESETS:
                    PRESETS[_k] = _v
    except Exception:
        pass


def indices_sha256(values):
    return hashlib.sha256(torch.tensor(values, dtype=torch.int64).numpy().tobytes()).hexdigest()


@contextmanager
def observe_frozen(model, data_identity):
    """Collect one prediction per image from a sequential frozen loader, without modifying forward."""
    trace = {k: [] for k in ("predictions", "decision_steps", "effective_steps", "mean_abs_recurrent_current",
                             "nonzero_recurrent_steps")}

    def capture(module, args, details):
        if module.training:
            raise ValueError("MNIST frozen observer invoked during online training")
        predictions = details["predictions"].detach().tolist()
        steps = details["decision_steps"].detach().tolist()
        effective = details["effective_steps"].detach().tolist()
        current = details["recurrent_mean_abs_current"].detach().tolist()
        events = details["nonzero_recurrent_steps"].detach().tolist()
        assert len(predictions) == len(steps) == len(effective) == len(current) == len(events)
        for p, t, n, c, e in zip(predictions, steps, effective, current, events):
            assert -1 <= p < module.cfg.num_classes and 1 <= n <= module.cfg.num_steps
            assert (p < 0 and n == module.cfg.num_steps) or (p >= 0 and t+1 == n)
            assert math.isfinite(c) and c >= 0 and type(e) is int and 0 <= e < n and (e > 0) == (c > 0)
            trace["predictions"].append(p)
            trace["decision_steps"].append(t+1 if p >= 0 else None)
            trace["effective_steps"].append(n)
            trace["mean_abs_recurrent_current"].append(c)
            trace["nonzero_recurrent_steps"].append(e)

    handle = model.register_forward_hook(capture)
    try:
        yield trace
        assert len(trace["predictions"]) == len(data_identity["indices"])
    finally:
        handle.remove()


def summarize_mode(trace, labels):
    return {**trace, "correct": sum(p == y for p, y in zip(trace["predictions"], labels)),
            "decided": sum(p >= 0 for p in trace["predictions"]),
            "feedback_images": sum(n > 0 for n in trace["nonzero_recurrent_steps"]),
            "feedback_step_events": sum(trace["nonzero_recurrent_steps"])}


def contrast(left, right, labels):
    """Count destination corrections / losses when moving left to right."""
    assert len(left) == len(right) == len(labels)
    gain = sum(a != y and b == y for a,b,y in zip(left,right,labels))
    loss = sum(a == y and b != y for a,b,y in zip(left,right,labels))
    wrong = sum(a != b and a != y and b != y for a,b,y in zip(left,right,labels))
    return dict(changed_predictions=gain+loss+wrong, gained_correct=gain, lost_correct=loss,
                wrong_to_wrong_changed=wrong, destination_minus_source=gain-loss)


def common(epoch, identity, tensor_sha256):
    return dict(epoch=epoch, samples=len(identity["indices"]), indices_sha256=indices_sha256(identity["indices"]),
                labels_sha256=indices_sha256(identity["labels"]), tensor_sha256=tensor_sha256)


def pack_native(observation, epoch, data_identity, train_metric):
    native = summarize_mode(observation, data_identity["labels"])
    assert data_identity["labels"] == train_metric["labels"] and native["predictions"] == train_metric["predictions"]
    assert native["correct"] == train_metric["correct"] and native["feedback_images"] == native["feedback_step_events"] == 0
    assert train_metric["frozen"] and train_metric["mean_abs_recurrent_current"] == 0
    return dict(**common(epoch, data_identity, train_metric["tensor_sha256"]), training_forward_enabled=False,
                native=native)


def compare_on_frozen(model, loader, observation, epoch, data_identity, known_tensor_hash=None):
    assert model.cfg.recurrent_forward_enabled is True
    tensor_hash = known_tensor_hash or tensor_state_hash(model)
    mode = model.training
    try:
        model.cfg.recurrent_forward_enabled = False
        with observe_frozen(model, data_identity) as disabled:
            off_metric = frozen_evaluate(model, loader, predictions=True, known_tensor_hash=tensor_hash)
    finally:
        model.cfg.recurrent_forward_enabled = True
        assert model.training == mode
    on = summarize_mode(observation, data_identity["labels"])
    off = pack_native(disabled, epoch, data_identity, off_metric)["native"]
    assert off_metric["tensor_sha256"] == tensor_hash
    delta = contrast(on["predictions"], off["predictions"], data_identity["labels"])
    assert delta["destination_minus_source"] == off["correct"]-on["correct"]
    assert all(events or (a == b and ta == tb) for events,a,b,ta,tb in zip(on["nonzero_recurrent_steps"],
               on["predictions"], off["predictions"], on["decision_steps"], off["decision_steps"]))
    summary = dict(on_correct=on["correct"], off_correct=off["correct"], feedback_images=on["feedback_images"],
                   feedback_step_events=on["feedback_step_events"], correct_only_when_on=delta["lost_correct"],
                   correct_only_when_off=delta["gained_correct"], on_minus_off_correct=on["correct"]-off["correct"], **delta)
    return dict(**common(epoch, data_identity, tensor_hash), training_forward_enabled=True, on=on, off=off,
                summary=summary)


HISTORY_FORMAT = 'mnist_snn_single_hidden_feedback500_signed_v1'


NORM_MODES = ('fixed_l2', 'oja', 'soft_l1', 'synaptic_scaling', 'hybrid', 'none')


def validate_norm_modes(modes, num_hidden):
    modes = list(modes)
    if len(modes) != num_hidden + 1 or any(mode not in NORM_MODES for mode in modes):
        raise ValueError(f"norm_modes 须为每层一个模式（隐藏层在前、输出层最后），可选 {NORM_MODES}")
    if modes[-1] in ("synaptic_scaling", "hybrid"):
        raise ValueError("Softmax 输出不是独立放电率，输出层不允许 synaptic_scaling 或 hybrid")
    return modes


@dataclass
class Config:
    # ===== 运行方式 =====
    run_mode: str = "train"  # "train" 或 "replot"
    history_path: str = ""
    history_save_path: str | None = None
    seed: int = 3407
    split_seed: int = 2026
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_root: str = "./data"
    run_root: str = "runs_mnist_snn_single_hidden_feedback256_signed"
    num_workers: int = 0
    batch_size: int = 1
    epochs: int = 10000
    validation_size: int = 5000
    train_size: int = MODEL_PARAMS["train_size"]  # MNIST 训练集不放回抽样数，60000 表示全量。

    # ===== 网络结构 =====
    input_dim: int = 784
    hidden_dims: list[int] = field(default_factory=lambda: [256])
    num_classes: int = 10
    input_scale: float = 1.0
    scale_linear_by_sqrt_fan_in: bool = True
    # uniform 随机初始化使 E[每行 ||W||²] = init_weight_scale²。
    # 这不是逐行精确归一化；训练时使用 norm_modes 指定的机制。
    init_weight_scale: float = 5.0

    # ===== SNN 时间动力学；每个列表均为隐藏层在前、输出层最后 =====
    num_steps: int = 32
    input_encoding: str = "rate"  # rate / poisson / current
    eval_input_encoding: str = "rate"  # rate / current；确定性评估
    # 隐藏与输出每步同步更新；输出默认保留 0.95 的膜电位。
    lif_decays: list[float] = field(default_factory=lambda: [0.9, 0.95])
    # 单隐藏层和输出层的阈值均为可调起点，尚未针对新结构优化。
    lif_thresholds: list[float] = field(default_factory=lambda: [0.5, 0.5])
    kwta_reset_suppressed: bool = True
    hidden_refractory_steps: int = 0
    recurrent_forward_enabled: bool = True
    # 首次输出发放完成决策；概率仅用于监控，静默 prediction=-1。
    readout: str = "first_spike"  # 本结构只允许首脉冲读出。
    readout_temperature: float = 1.0
    evaluate_test: bool = True  # 从周期测试和首次全拟合测试设置推导
    cpu_threads: int = 2
    stop_after_descents: int = 0
    # 输出使用首发胜者动作门控的因果 pre→post R-STDP。
    output_rule: str = "first_spike_rstdp"
    time_step_ms: float = 1.0
    rstdp_tau_pre_ms: float = 20.0
    rstdp_tau_elig_ms: float = 75.0
    rstdp_weight_min: float = -1.0
    rstdp_weight_max: float = 1.0
    output_noise_std: float = 0.015

    # ===== 各层学习率、Oja 系数（隐藏层在前，输出层在后） =====
    lrs: list[float] = field(default_factory=lambda: [2e-2, 6e-3])
    oja_betas: list[float] = field(default_factory=lambda: [2, 2])
    norm_modes: list[str] = field(default_factory=lambda: ["oja", "none"])
    l2_targets: list[float] = field(default_factory=lambda: [5.0, 5.0])
    # 每行初始 L1 * multiplier 为其固定预算，保存于模型 persistent buffer。
    l1_budget_multipliers: list[float] = field(default_factory=lambda: [1.0, 1.0])
    l1_strength: float = 0.2
    max_norm_log_step: float = 0.1
    activity_ema_beta: float = 0.99
    # 每个隐藏层一个阈上候选率目标 (0, 1]；每个神经元拥有独立 EMA。
    homeo_activity_targets: list[float] = field(default_factory=lambda: [0.5])
    homeo_lr: float = 0.001
    max_homeo_log_step: float = 0.01
    # hybrid 仅超过初始 L1 预算的此倍数时施加负向软校正，非硬上限。
    hybrid_budget_cap_multiplier: float = 1.5
    lr_decay_every: int = 0  # 0 禁用；正整数表示每多少 epoch 衰减
    lr_decay_gamma: float = 0.5

    # ===== 隐藏层正确样本正奖励；输出胜者正确正奖励、错误负奖励 =====
    hebb_a_plus: float = 1.0
    hebb_a_minus: float = 0.0  # 与 a_plus 之差是学习系数；错误惩罚由 global_reward_neg 控制。
    global_reward_pos: float = 1.0
    global_reward_neg: float = 0.3
    wrong_class_suppress: float = 0.0
    correct_class_boost_on_error: float = 0.0
    # 为明确关闭旧功能而保留；非 0 将报错，模型内无累计缓冲。
    hebb_update_after_n_activations: int = 0

    # ===== k-WTA：默认固定比例，可选停滞压缩/逐 epoch 回升 =====
    k_wta_sparsities: list[float] = field(default_factory=lambda: [0.2])
    min_k_wta_sparsities: list[float] | None = None
    kwta_count_mode: str = "floor"
    adaptive_sparsity_by_train_acc: bool = True
    sparsity_patience_epochs: int = 1
    sparsity_compress_factor: float = 0.95
    train_acc_improve_tol: float = 1e-6
    sparsity_recovery_epochs: int = 80

    # ===== 日志、保存和绘图 =====
    monitor_hebb_balance: bool = True
    monitor_print_every_epoch: int = 1
    log_every_samples: int = 5000
    save_every: int = 10
    live_plot: bool = True
    save_plots: bool = True
    plot_every_epoch: int = 1
    plot_refresh_seconds: float = 2.0
    plot_save_seconds: float = 30.0
    plot_backend: str = "auto"

    # Separate recurrent parameters; lrs/oja_betas continue to describe FF/OUT.
    recurrent_init_scale: float = 1.0
    recurrent_lr: float = 0.02
    recurrent_oja_beta: float = 4.0
    recurrent_allow_self_connections: bool = False
    recurrent_scale_by_sqrt_fan_in: bool = True
    recurrent_rule: str = "causal_step_oja"
    recurrent_feedback_delay_steps: int = 1
    recurrent_normalization: str = "per_sample_effective_steps_then_rewarded_samples"
    forward_backend: str = "script"
    activity_rate_denominator: str = "per_sample_effective_steps"
    reward_timing: str = "fixed_window_end"
    stop_after_recoveries: int = 3
    rec_oja_idle_gamma: float = 1.0
    hidden_adapt_jump: float = 0.0
    hidden_adapt_decay: float = 0.8
    out_syn_beta: float = 0.0
    out_lateral_inh: float = 0.0
    rec_apical_gain: float = 0.0
    rec_lateral_inh: float = 0.0
    rpe_rival_tau: float = 0.0
    rec_ne_boost: float = 0.0
    out_rival_ltd: float = 0.0
    in_err_ach: float = 0.0
    out_d2_surround: float = 0.0
    rec_apical_sat: float = 0.0
    rec_surprise_boost: float = 0.0
    rec_homeo_floor: float = 0.0
    out_urgency_hold: float = 0.0
    # ===== 第二阶段：五大回环增容量机制参数 =====
    ff_std_drop: float = 0.0
    ff_std_floor: float = 0.25
    rec_sqrt_k_scale: float = 0.0
    rec_err_apical: float = 0.0
    rec_err_recruit: float = 0.5
    rec_signed_limit: float = 0.0
    out_spike_target: int = 1
    port_split_frac: float = 0.0
    port_rec_thr_scale: float = 0.45
    out_conflict_margin: float = 0.0
    rpe_min_floor: float = 0.10
    max_recurrent_hops: int = 0
    post_onset_hops: int = 0
    in_winner_spec: float = 0.0

    def __post_init__(self):
        if isinstance(self.in_winner_spec, bool) or not math.isfinite(self.in_winner_spec) or not 0.0 <= self.in_winner_spec <= 1.0:
            raise ValueError("in_winner_spec must be in [0.0, 1.0]")
        if type(self.post_onset_hops) is not int or not 0 <= self.post_onset_hops <= 16:
            raise ValueError("post_onset_hops must be an integer in [0, 16]")
        if isinstance(self.out_conflict_margin, bool) or not math.isfinite(self.out_conflict_margin) or not 0.0 <= self.out_conflict_margin <= 3.0:
            raise ValueError("out_conflict_margin must be in [0.0, 3.0]")
        if isinstance(self.rpe_min_floor, bool) or not math.isfinite(self.rpe_min_floor) or not 0.0 <= self.rpe_min_floor <= 1.0:
            raise ValueError("rpe_min_floor must be in [0.0, 1.0]")
        if isinstance(self.ff_std_drop, bool) or not math.isfinite(self.ff_std_drop) or not 0.0 <= self.ff_std_drop <= 1.0:
            raise ValueError("ff_std_drop must be in [0.0, 1.0]")
        if isinstance(self.ff_std_floor, bool) or not math.isfinite(self.ff_std_floor) or not 0.0 <= self.ff_std_floor <= 1.0:
            raise ValueError("ff_std_floor must be in [0.0, 1.0]")
        if isinstance(self.rec_sqrt_k_scale, bool) or not math.isfinite(self.rec_sqrt_k_scale) or not 0.0 <= self.rec_sqrt_k_scale <= 2.0:
            raise ValueError("rec_sqrt_k_scale must be in [0.0, 2.0]")
        if isinstance(self.rec_err_apical, bool) or not math.isfinite(self.rec_err_apical) or self.rec_err_apical < 0.0:
            raise ValueError("rec_err_apical must be finite and >= 0.0")
        if isinstance(self.rec_err_recruit, bool) or not math.isfinite(self.rec_err_recruit) or not 0.0 <= self.rec_err_recruit <= 2.0:
            raise ValueError("rec_err_recruit must be in [0.0, 2.0]")
        if isinstance(self.rec_signed_limit, bool) or not math.isfinite(self.rec_signed_limit) or not 0.0 <= self.rec_signed_limit <= 2.0:
            raise ValueError("rec_signed_limit must be in [0.0, 2.0]")
        if type(self.out_spike_target) is not int or not 1 <= self.out_spike_target <= 8:
            raise ValueError("out_spike_target must be an integer in [1, 8]")
        if isinstance(self.port_split_frac, bool) or not math.isfinite(self.port_split_frac) or not 0.0 <= self.port_split_frac <= 0.495:
            raise ValueError("port_split_frac must be in [0.0, 0.495]")
        if isinstance(self.port_rec_thr_scale, bool) or not math.isfinite(self.port_rec_thr_scale) or not 0.05 <= self.port_rec_thr_scale <= 1.5:
            raise ValueError("port_rec_thr_scale must be in [0.05, 1.5]")
        if type(self.max_recurrent_hops) is not int or not 0 <= self.max_recurrent_hops <= 64:
            raise ValueError("max_recurrent_hops must be an integer in [0, 64]")
        if isinstance(self.rec_oja_idle_gamma, bool) or not math.isfinite(self.rec_oja_idle_gamma) or not 0.0 <= self.rec_oja_idle_gamma <= 1.0:
            raise ValueError("rec_oja_idle_gamma must be in [0.0, 1.0]")
        if isinstance(self.hidden_adapt_jump, bool) or not math.isfinite(self.hidden_adapt_jump) or self.hidden_adapt_jump < 0.0:
            raise ValueError("hidden_adapt_jump must be finite and >= 0.0")
        if isinstance(self.hidden_adapt_decay, bool) or not math.isfinite(self.hidden_adapt_decay) or not 0.0 <= self.hidden_adapt_decay <= 1.0:
            raise ValueError("hidden_adapt_decay must be in [0.0, 1.0]")
        if isinstance(self.out_syn_beta, bool) or not math.isfinite(self.out_syn_beta) or not 0.0 <= self.out_syn_beta < 1.0:
            raise ValueError("out_syn_beta must be in [0.0, 1.0)")
        if isinstance(self.out_lateral_inh, bool) or not math.isfinite(self.out_lateral_inh) or not 0.0 <= self.out_lateral_inh <= 2.0:
            raise ValueError("out_lateral_inh must be in [0.0, 2.0]")
        if isinstance(self.rec_apical_gain, bool) or not math.isfinite(self.rec_apical_gain) or self.rec_apical_gain < 0.0:
            raise ValueError("rec_apical_gain must be finite and >= 0.0")
        if isinstance(self.rec_lateral_inh, bool) or not math.isfinite(self.rec_lateral_inh) or not 0.0 <= self.rec_lateral_inh <= 2.0:
            raise ValueError("rec_lateral_inh must be in [0.0, 2.0]")
        if isinstance(self.rpe_rival_tau, bool) or not math.isfinite(self.rpe_rival_tau) or self.rpe_rival_tau < 0.0:
            raise ValueError("rpe_rival_tau must be finite and >= 0.0")
        if isinstance(self.rec_ne_boost, bool) or not math.isfinite(self.rec_ne_boost) or self.rec_ne_boost < 0.0:
            raise ValueError("rec_ne_boost must be finite and >= 0.0")
        if isinstance(self.out_rival_ltd, bool) or not math.isfinite(self.out_rival_ltd) or self.out_rival_ltd < 0.0:
            raise ValueError("out_rival_ltd must be finite and >= 0.0")
        if isinstance(self.in_err_ach, bool) or not math.isfinite(self.in_err_ach) or self.in_err_ach < 0.0:
            raise ValueError("in_err_ach must be finite and >= 0.0")
        if isinstance(self.out_d2_surround, bool) or not math.isfinite(self.out_d2_surround) or self.out_d2_surround < 0.0:
            raise ValueError("out_d2_surround must be finite and >= 0.0")
        if isinstance(self.rec_apical_sat, bool) or not math.isfinite(self.rec_apical_sat) or self.rec_apical_sat < 0.0:
            raise ValueError("rec_apical_sat must be finite and >= 0.0")
        if isinstance(self.rec_surprise_boost, bool) or not math.isfinite(self.rec_surprise_boost) or self.rec_surprise_boost < 0.0:
            raise ValueError("rec_surprise_boost must be finite and >= 0.0")
        if isinstance(self.rec_homeo_floor, bool) or not math.isfinite(self.rec_homeo_floor) or not 0.0 <= self.rec_homeo_floor <= 1.0:
            raise ValueError("rec_homeo_floor must be in [0.0, 1.0]")
        if isinstance(self.out_urgency_hold, bool) or not math.isfinite(self.out_urgency_hold) or not 0.0 <= self.out_urgency_hold <= 5.0:
            raise ValueError("out_urgency_hold must be in [0.0, 5.0]")
        for name in ("live_plot", "save_plots"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} 必须为 bool")
        for name in ("plot_refresh_seconds", "plot_save_seconds"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} 必须为有限正数（秒）")
        if not isinstance(self.plot_backend, str) or not self.plot_backend.strip():
            raise ValueError("plot_backend 必须为非空字符串，例如 auto、TkAgg、QtAgg")
        for name in ("recurrent_init_scale", "recurrent_lr", "recurrent_oja_beta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.recurrent_oja_beta <= 0:
            raise ValueError("recurrent_oja_beta must be positive")
        if not isinstance(self.recurrent_allow_self_connections, bool) or not isinstance(self.recurrent_scale_by_sqrt_fan_in, bool):
            raise ValueError("recurrent connection/scaling flags must be bool")
        if type(self.recurrent_forward_enabled) is not bool:
            raise ValueError("recurrent_forward_enabled must be boolean")
        if type(self.hidden_refractory_steps) is not int or not 0 <= self.hidden_refractory_steps <= 64:
            raise ValueError("hidden_refractory_steps must be an integer in [0,64]")
        if self.recurrent_rule != "causal_step_oja":
            raise ValueError("recurrent_rule must be causal_step_oja")
        if isinstance(self.recurrent_feedback_delay_steps, bool) or self.recurrent_feedback_delay_steps != 1:
            raise ValueError("recurrent feedback must have a one-step causal delay")
        if self.recurrent_normalization != "per_sample_effective_steps_then_rewarded_samples":
            raise ValueError("recurrent normalization convention cannot be changed")
        if self.forward_backend not in ("script", "reference"):
            raise ValueError("forward_backend must be script or reference")
        if self.activity_rate_denominator != "per_sample_effective_steps":
            raise ValueError("loop activity rates must use per_sample_effective_steps")
        if self.reward_timing != "fixed_window_end":
            raise ValueError("loop reward timing must be fixed_window_end")
        if len(self.hidden_dims) != 1:
            raise ValueError("loop requires exactly one hidden layer")
        if isinstance(self.num_steps, bool) or not isinstance(self.num_steps, int) or not 1 <= self.num_steps <= 64:
            raise ValueError("num_steps must be an integer in [1,64]")
        if self.readout != "first_spike" or self.output_rule != "first_spike_rstdp":
            raise ValueError("loop only supports first_spike / first_spike_rstdp")
        if self.wrong_class_suppress != 0:
            raise ValueError("extra wrong-class suppression remains unsupported")
        if self.stop_after_descents != 0:
            raise ValueError("stop_after_descents is forbidden; finish full recoveries")
        if isinstance(self.stop_after_recoveries, bool) or self.stop_after_recoveries != 3:
            raise ValueError("standalone loop scoring requires exactly 3 recoveries")
        if not isinstance(self.evaluate_test, bool):
            raise ValueError("evaluate_test 必须为 bool")
        if isinstance(self.cpu_threads, bool) or not isinstance(self.cpu_threads, int) or self.cpu_threads < 1:
            raise ValueError("cpu_threads 必须是正整数")
        if (isinstance(self.stop_after_descents, bool) or not isinstance(self.stop_after_descents, int)
                or self.stop_after_descents < 0):
            raise ValueError("stop_after_descents 必须是非负整数")
        if self.stop_after_descents and (not self.adaptive_sparsity_by_train_acc or not self.hidden_dims):
            raise ValueError("按下降周期停止需要启用自适应 k-WTA 且至少有一层隐藏层")
        positive_ints = (
            "input_dim", "num_classes", "batch_size", "epochs", "num_steps",
            "validation_size", "save_every", "log_every_samples",
            "monitor_print_every_epoch", "plot_every_epoch",
            "sparsity_patience_epochs", "sparsity_recovery_epochs",
        )
        for name in positive_ints:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if type(self.train_size) is not int or not 1 <= self.train_size <= 60000:
            raise ValueError("train_size 必须是 1 至 60000 之间的整数")
        if self.sparsity_recovery_epochs < 2:
            raise ValueError("sparsity_recovery_epochs 必须至少为 2")
        for name in ("seed", "split_seed", "num_workers", "lr_decay_every"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} 必须是非负整数")
        if (
            isinstance(self.hebb_update_after_n_activations, bool)
            or not isinstance(self.hebb_update_after_n_activations, int)
            or self.hebb_update_after_n_activations != 0
        ):
            raise ValueError("本版本已关闭累计激活功能；hebb_update_after_n_activations 必须为 0")
        if self.run_mode not in ("train", "replot"):
            raise ValueError("run_mode 必须是 train 或 replot")
        if self.kwta_count_mode not in ("floor", "ceil", "round"):
            raise ValueError("kwta_count_mode 必须是 floor、ceil 或 round")
        self.hidden_dims = list(self.hidden_dims)
        if any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in self.hidden_dims):
            raise ValueError("hidden_dims 必须由正整数构成")
        layer_count = len(self.hidden_dims) + 1
        self.norm_modes = validate_norm_modes(self.norm_modes, len(self.hidden_dims))
        if self.input_encoding not in ("rate", "poisson", "current"):
            raise ValueError("input_encoding 必须是 rate、poisson 或 current")
        if self.eval_input_encoding not in ("rate", "current"):
            raise ValueError("eval_input_encoding 必须是 rate 或 current，以保证确定性评估")
        if self.readout not in ("spike_membrane", "spike_rate", "membrane", "first_spike"):
            raise ValueError("readout 必须是 spike_membrane、spike_rate、membrane 或 first_spike")
        if self.output_rule not in ("legacy", "first_spike_rstdp"):
            raise ValueError("output_rule 必须是 legacy 或 first_spike_rstdp")
        if (self.output_rule == "first_spike_rstdp") != (self.readout == "first_spike"):
            raise ValueError("first_spike_rstdp 与 first_spike 读出必须同时设置")
        for name in ("time_step_ms", "rstdp_tau_pre_ms", "rstdp_tau_elig_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数（毫秒）")
        if (
            isinstance(self.rstdp_weight_min, bool) or isinstance(self.rstdp_weight_max, bool)
            or not math.isfinite(self.rstdp_weight_min) or not math.isfinite(self.rstdp_weight_max)
            or not self.rstdp_weight_min < 0 < self.rstdp_weight_max
        ):
            raise ValueError("Signed R-STDP 权重须满足 -inf < rstdp_weight_min < 0 < rstdp_weight_max < inf")
        if isinstance(self.output_noise_std, bool) or not math.isfinite(self.output_noise_std) or self.output_noise_std < 0:
            raise ValueError("output_noise_std 必须是有限非负数")
        if not math.isfinite(self.readout_temperature) or self.readout_temperature <= 0:
            raise ValueError("readout_temperature 必须是有限正数")
        if not isinstance(self.kwta_reset_suppressed, bool):
            raise ValueError("kwta_reset_suppressed 必须为 bool")
        self.lif_decays = [float(v) for v in self.lif_decays]
        self.lif_thresholds = [float(v) for v in self.lif_thresholds]
        if len(self.lif_decays) != layer_count or any(
            not math.isfinite(v) or not 0 <= v <= 1 for v in self.lif_decays
        ):
            raise ValueError("lif_decays 须为每层一个 [0, 1] 内有限数；1 表示无泄漏 IF")
        if len(self.lif_thresholds) != layer_count or any(
            not math.isfinite(v) or v <= 0 for v in self.lif_thresholds
        ):
            raise ValueError("lif_thresholds 须为每层一个有限正数")
        for name, length in (
            ("l2_targets", layer_count), ("l1_budget_multipliers", layer_count),
            ("homeo_activity_targets", len(self.hidden_dims)),
        ):
            values = [float(v) for v in getattr(self, name)]
            if len(values) != length or any(not math.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f"{name} 须有 {length} 个有限正数")
            setattr(self, name, values)
        if any(v > 1 for v in self.homeo_activity_targets):
            raise ValueError("SNN homeo_activity_targets 是候选率，须在 (0, 1] 内")
        for name in ("max_norm_log_step", "max_homeo_log_step", "hybrid_budget_cap_multiplier"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限正数")
        for name in ("homeo_lr",):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须是有限非负数")
        if not math.isfinite(self.l1_strength) or not 0 <= self.l1_strength <= 1:
            raise ValueError("l1_strength 必须在 [0, 1] 内；0 关闭预算校正，1 仍受单步 log 限幅")
        if not 0 <= self.activity_ema_beta < 1:
            raise ValueError("activity_ema_beta 必须在 [0, 1) 内")
        self.lrs = [float(v) for v in self.lrs]
        self.oja_betas = [float(v) for v in self.oja_betas]
        if len(self.lrs) != layer_count or len(self.oja_betas) != layer_count:
            raise ValueError("lrs 和 oja_betas 长度必须等于隐藏层数 + 1")
        if any(not math.isfinite(v) or v < 0 for v in self.lrs):
            raise ValueError("学习率必须是有限的非负数；0 表示冻结该层")
        if any(not math.isfinite(v) or v <= 0 for v in self.oja_betas):
            raise ValueError("oja_betas 必须是有限的正数")
        for name in ("input_scale", "init_weight_scale"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须是有限的正数")
        for name in (
            "hebb_a_plus", "hebb_a_minus", "global_reward_pos", "global_reward_neg",
            "wrong_class_suppress", "correct_class_boost_on_error", "train_acc_improve_tol",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} 必须是有限的非负数")
        if self.hebb_a_plus <= self.hebb_a_minus:
            raise ValueError("必须满足 hebb_a_plus > hebb_a_minus，以免 Oja 阻尼反号或学习关闭")
        if not 0 < self.lr_decay_gamma <= 1:
            raise ValueError("lr_decay_gamma 必须在 (0, 1] 内")
        if not 0 < self.sparsity_compress_factor < 1:
            raise ValueError("sparsity_compress_factor 必须在 (0, 1) 内")
        self.k_wta_sparsities = list(self.k_wta_sparsities)
        self.min_k_wta_sparsities = (
            [0.005] * len(self.hidden_dims)
            if self.min_k_wta_sparsities is None else list(self.min_k_wta_sparsities)
        )
        if (
            len(self.k_wta_sparsities) != len(self.hidden_dims)
            or len(self.min_k_wta_sparsities) != len(self.hidden_dims)
        ):
            raise ValueError("k-WTA 参数长度必须等于隐藏层数")
        if any(
            not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi <= 1)
            for lo, hi in zip(self.min_k_wta_sparsities, self.k_wta_sparsities)
        ):
            raise ValueError("k-WTA 参数必须满足 0 < minimum <= initial <= 1")


def kwta_count(width, sparsity, mode="floor"):
    rounding = {"floor": math.floor, "ceil": math.ceil, "round": round}[mode]
    return max(1, min(width, int(rounding(width * float(sparsity)))))


def oja_delta(pre, post, modulation, weights, beta, coefficient=1.0):
    """返回 (总更新, Hebb 项, Oja 阻尼项)，均尚未乘学习率。

    分母为至少有一个非零 modulation 的样本数；pre 使用原始层输入。
    SNN 的 pre/post 为每样本有效步数上的时间均值；阻尼使用 post_rate**2。
    LIF/k-WTA 不满足线性 Oja 假设，beta 是经验稳定系数。
    abs(modulation) 使负奖励不会把阻尼变成反衰减。
    """
    if modulation.ndim == 1:
        modulation = modulation[:, None]
    valid = modulation.abs().sum(dim=1) > 0
    if not valid.any():
        return None
    x, y, m = pre[valid], post[valid], modulation[valid]
    hebb = coefficient * ((m * y).T @ x) / x.shape[0]
    damp = coefficient * beta * (m.abs() * y.square()).mean(dim=0)[:, None] * weights
    return hebb - damp, hebb, damp


def _loop_reference(
    h: torch.Tensor, hidden_weight: torch.Tensor, output_weight: torch.Tensor,
    recurrent_weight: torch.Tensor, recurrent_divisor: float,
    hidden_decay: float, output_decay: float, hidden_threshold: float,
    output_threshold: float, hidden_divisor: float, output_divisor: float,
    k: int, steps: int, encoding: str, reset_suppressed: bool,
    training: bool, noise_std: float, pre_decay: float,
    eligibility_decay: float, record_spikes: bool, recurrent_forward_enabled: bool = True,
    hidden_refractory_steps: int = 0,
    hidden_adapt_jump: float = 0.0,
    hidden_adapt_decay: float = 0.8,
    out_syn_beta: float = 0.0,
    out_lateral_inh: float = 0.0,
    rec_apical_gain: float = 0.0,
    rec_lateral_inh: float = 0.0,
    rpe_rival_tau: float = 0.0,
    out_rival_ltd: float = 0.0,
    out_d2_surround: float = 0.0,
    rec_apical_sat: float = 0.0,
    rec_surprise_boost: float = 0.0,
    out_urgency_hold: float = 0.0,
    ff_std_drop: float = 0.0,
    ff_std_floor: float = 0.25,
    out_spike_target: int = 1,
    max_recurrent_hops: int = 0,
    port_split_frac: float = 0.0,
    port_rec_thr_scale: float = 0.45,
    out_conflict_margin: float = 0.0,
    post_onset_hops: int = 0,
) -> Dict[str, torch.Tensor]:
    """Shared mathematical reference, separately compiled for production dispatch.

    Random draws use a fixed full-batch shape on each executed timestep. Values
    for inactive rows are discarded; all neuron and encoder state is frozen.
    Global all-inactive termination avoids all further draws. Saving the RNG
    state and DataLoader generator state therefore reproduces resumed batches.
    """
    batch = h.shape[0]
    hidden_width = hidden_weight.shape[0]
    output_width = output_weight.shape[0]
    drive = h if encoding == "current" else h.clamp(0.0, 1.0)
    phase = torch.zeros_like(h)
    input_sum = torch.zeros_like(h)
    hidden_membrane = h.new_zeros((batch, hidden_width))
    # This local timer has one entry per sample and hidden neuron. R=0 takes
    # the original arithmetic path and needs no per-neuron timer storage.
    can_fire_at = torch.zeros((batch if hidden_refractory_steps else 0, hidden_width),
                              dtype=torch.long, device=h.device)
    adapt_thresh = h.new_zeros((batch if hidden_adapt_jump > 0.0 else 0, hidden_width))
    output_membrane = h.new_zeros((batch, output_width))
    out_syn_current = h.new_zeros((batch if out_syn_beta > 0.0 else 0, output_width))
    previous_hidden_spikes = torch.zeros_like(hidden_membrane)
    recurrent_pre_sum = torch.zeros_like(hidden_membrane)
    recurrent_current_abs_sum = h.new_zeros((batch,))
    nonzero_recurrent_steps = torch.zeros((batch,), dtype=torch.long, device=h.device)
    hidden_count = torch.zeros_like(hidden_membrane)
    output_count = torch.zeros_like(output_membrane)
    candidate_count = torch.zeros_like(hidden_membrane)
    pre_trace = torch.zeros_like(hidden_membrane)
    eligibility_at_decision = torch.zeros_like(pre_trace)
    btsp_track = (post_onset_hops > 0)
    track_rival = (rpe_rival_tau > 0.0) or (out_rival_ltd > 0.0) or (out_d2_surround > 0.0) or (rec_surprise_boost > 0.0) or btsp_track
    track_rival1 = (out_rival_ltd > 0.0) or (out_d2_surround > 0.0) or btsp_track
    decision_rival_gap = h.new_zeros((batch if track_rival else 0,))
    decision_rival_idx = torch.zeros((batch if track_rival1 else 0,), dtype=torch.long, device=h.device)
    decision_rival_v = h.new_zeros((batch if track_rival1 else 0,))
    decision_voltages = h.new_zeros((batch if out_d2_surround > 0.0 else 0, output_width))
    onset_steps = torch.full((batch if post_onset_hops > 0 else 0,), -1, dtype=torch.long, device=h.device)
    last_rec_v = h.new_zeros((batch if (post_onset_hops > 0 and training) else 0, hidden_width))
    last_step_v = h.new_zeros((batch if training else 0, hidden_width))
    urgency_decay = h.new_ones((batch if out_urgency_hold > 0.0 else 0, 1))
    conflict_decay = h.new_ones((batch if out_conflict_margin > 0.0 else 0, 1))
    ff_vesicle = h.new_ones((batch if ff_std_drop > 0.0 else 0, h.shape[1]))
    rec_hops_used = torch.zeros((batch if max_recurrent_hops > 0 else 0,), dtype=torch.long, device=h.device)
    n_spec = int(round(float(hidden_width) * port_split_frac)) if port_split_frac > 0.0 else 0
    use_port = (port_split_frac > 0.0) and (n_spec > 0) and (2 * n_spec < hidden_width)
    neuron_thr_vec = h.new_full((1 if use_port else 0, hidden_width), hidden_threshold)
    out_only_mask = h.new_zeros((1 if use_port else 0, hidden_width))
    if use_port:
        neuron_thr_vec[:, hidden_width - n_spec : hidden_width] = hidden_threshold * port_rec_thr_scale
        out_only_mask[:, hidden_width - n_spec : hidden_width] = 1.0
    pre_seen = torch.zeros(batch, dtype=torch.bool, device=h.device)
    active = torch.ones(batch, dtype=torch.bool, device=h.device)
    effective_steps = torch.zeros(batch, dtype=torch.long, device=h.device)
    predictions = torch.full((batch,), -1, dtype=torch.long, device=h.device)
    decision_steps = torch.full((batch,), steps, dtype=torch.long, device=h.device)
    first_steps = torch.full((batch, output_width), steps, dtype=torch.long, device=h.device)
    ties = torch.zeros(batch, dtype=torch.bool, device=h.device)
    exact_ties = torch.zeros_like(ties)
    invalid = torch.zeros((), dtype=torch.bool, device=h.device)
    trace_steps = steps if record_spikes else 0
    input_spikes = h.new_zeros((trace_steps, batch, h.shape[1]))
    # Training needs the causal pair sequence; eval only allocates it on request.
    hidden_trace_steps = steps if (training or record_spikes) else 0
    hidden_spikes = h.new_zeros((hidden_trace_steps, batch, hidden_width))
    recurrent_pre_spikes = torch.zeros_like(hidden_spikes)
    output_spikes = h.new_zeros((trace_steps, batch, output_width))
    simulated_steps = 0
    for time_index in range(steps):
        if not bool(active.any()):
            break
        active_column = active[:, None]
        effective_steps.add_(active.to(torch.long))
        if encoding == "rate":
            # Only active samples advance their deterministic input phase.
            advanced_phase = phase + drive
            spikes = (advanced_phase >= 1.0).to(h.dtype) * active_column
            phase = torch.where(active_column, advanced_phase - spikes, phase)
        elif encoding == "poisson":
            spikes = (torch.rand_like(drive) < drive).to(h.dtype) * active_column
        else:
            spikes = drive * active_column
        if record_spikes:
            input_spikes[time_index] = spikes
        if ff_std_drop > 0.0:
            ff_drive_spikes = spikes * ff_vesicle
            ff_vesicle = torch.where(
                active_column,
                ff_vesicle - ff_std_drop * (ff_vesicle - ff_std_floor) * spikes,
                ff_vesicle,
            )
        else:
            ff_drive_spikes = spikes
        input_sum.add_(ff_drive_spikes)

        recurrent_pre = previous_hidden_spikes * active_column
        recurrent_pre_sum.add_(recurrent_pre)
        # The first step starts with a fresh, empty spike vector for each image.
        # Keep the original batched matrix product throughout the B32 test path.
        # OFF removes only the recurrent injection. Its causal spike pair
        # and learned synapses remain available to the original update rule.
        if not recurrent_forward_enabled or time_index == 0 or not bool((recurrent_pre != 0).any()):
            recurrent_current = torch.zeros_like(recurrent_pre)
        else:
            recurrent_current = F.linear(recurrent_pre, recurrent_weight) / recurrent_divisor
            if rec_lateral_inh > 0.0:
                has_r = (recurrent_pre != 0).any(dim=1, keepdim=True).to(h.dtype)
                if use_port and post_onset_hops > 0:
                    oo_start = hidden_width - n_spec
                    inh1 = rec_lateral_inh * recurrent_current[:, :oo_start].clamp_min(0.0).mean(dim=1, keepdim=True)
                    inh2 = rec_lateral_inh * recurrent_current[:, oo_start:].clamp_min(0.0).mean(dim=1, keepdim=True)
                    recurrent_current = torch.cat(
                        [recurrent_current[:, :oo_start] - has_r * inh1, recurrent_current[:, oo_start:] - has_r * inh2],
                        dim=1,
                    )
                else:
                    recurrent_current = recurrent_current - has_r * rec_lateral_inh * recurrent_current.clamp_min(0.0).mean(dim=1, keepdim=True)
        current = F.linear(ff_drive_spikes, hidden_weight) / hidden_divisor
        if rec_apical_gain > 0.0 and recurrent_forward_enabled:
            basal_depol = (hidden_membrane * hidden_decay + current).clamp_min(0.0)
            if rec_apical_sat > 0.0:
                basal_depol = torch.tanh(basal_depol / rec_apical_sat) * rec_apical_sat
            apical_factor = 1.0 + rec_apical_gain * basal_depol
            if out_only_mask.numel() > 0:
                apical_factor = torch.where(
                    out_only_mask > 0.5,
                    torch.full_like(apical_factor, 1.0 + 0.5 * rec_apical_gain),
                    apical_factor,
                )
            recurrent_current = recurrent_current * apical_factor
        if max_recurrent_hops > 0 and recurrent_forward_enabled:
            allow_hop_b = rec_hops_used < max_recurrent_hops
            allow_hop = allow_hop_b[:, None].to(h.dtype)
            recurrent_current = recurrent_current * allow_hop
        else:
            allow_hop_b = active
        current_l1 = recurrent_current.abs().sum(dim=1)
        if max_recurrent_hops > 0 and recurrent_forward_enabled:
            rec_hops_used = rec_hops_used + (current_l1 > 0).to(torch.long)
        recurrent_current_abs_sum.add_(current_l1)
        if not training:
            nonzero_recurrent_steps.add_(current_l1 > 0)
        if training or record_spikes:
            recurrent_pre_spikes[time_index] = recurrent_pre
        # Delayed feedback augments the current from the continuing image input.
        current = current + recurrent_current
        voltage = hidden_membrane * hidden_decay + current
        invalid.logical_or_(~torch.isfinite(voltage).all())
        if hidden_refractory_steps > 0:
            voltage = voltage.masked_fill(can_fire_at > time_index, 0.0)
        if last_step_v.numel() > 0:
            last_step_v = torch.where(active_column, voltage, last_step_v)
        if last_rec_v.numel() > 0 and recurrent_forward_enabled and time_index > 0:
            comp_rec_m = active & (recurrent_pre != 0).any(dim=1) & allow_hop_b
            last_rec_v = torch.where(comp_rec_m[:, None], voltage, last_rec_v)
        if neuron_thr_vec.numel() > 0:
            eff_threshold = neuron_thr_vec + adapt_thresh if hidden_adapt_jump > 0.0 else neuron_thr_vec.expand_as(voltage)
            eligible = (voltage >= eff_threshold) & active_column
            candidate_count.add_(eligible.to(h.dtype))
            emitted = eligible
            if post_onset_hops > 0:
                in_s = hidden_width - 2 * n_spec
                out_s = hidden_width - n_spec
                k_io = max(2, min(in_s, int(math.floor(float(in_s) * 0.22 + 0.5))))
                k_in = min(n_spec, max(1, (k * 7 + 4) // 8))
                k_out = min(n_spec, k)
                sc_port = voltage - eff_threshold
                idx_io = torch.topk(sc_port[:, :in_s], k_io, dim=1, sorted=False).indices
                idx_in = torch.topk(sc_port[:, in_s:out_s], k_in, dim=1, sorted=False).indices + in_s
                idx_out = torch.topk(sc_port[:, out_s:], k_out, dim=1, sorted=False).indices + out_s
                winners_mask = torch.zeros_like(eligible)
                winners_mask.scatter_(1, idx_io, True)
                winners_mask.scatter_(1, idx_in, True)
                winners_mask.scatter_(1, idx_out, True)
                emitted = eligible & winners_mask
            elif k < hidden_width:
                indices = torch.topk(voltage - eff_threshold, k, dim=1, sorted=False).indices
                winners_mask = torch.zeros_like(eligible).scatter_(1, indices, True)
                emitted = eligible & winners_mask
            if hidden_refractory_steps > 0:
                can_fire_at.masked_fill_(emitted, time_index + hidden_refractory_steps + 1)
            spikes = emitted.to(h.dtype)
            next_voltage = voltage - eff_threshold * spikes
            if hidden_adapt_jump > 0.0:
                adapt_thresh = torch.where(active_column, adapt_thresh * hidden_adapt_decay + hidden_adapt_jump * spikes, adapt_thresh)
        elif hidden_adapt_jump > 0.0:
            eff_threshold = hidden_threshold + adapt_thresh
            eligible = (voltage >= eff_threshold) & active_column
            candidate_count.add_(eligible.to(h.dtype))
            emitted = eligible
            if k < hidden_width:
                indices = torch.topk(voltage - adapt_thresh, k, dim=1, sorted=False).indices
                winners_mask = torch.zeros_like(eligible).scatter_(1, indices, True)
                emitted = eligible & winners_mask
            if hidden_refractory_steps > 0:
                can_fire_at.masked_fill_(emitted, time_index + hidden_refractory_steps + 1)
            spikes = emitted.to(h.dtype)
            next_voltage = voltage - eff_threshold * spikes
            adapt_thresh = torch.where(active_column, adapt_thresh * hidden_adapt_decay + hidden_adapt_jump * spikes, adapt_thresh)
        else:
            eligible = (voltage >= hidden_threshold) & active_column
            candidate_count.add_(eligible.to(h.dtype))
            emitted = eligible
            if k < hidden_width:
                indices = torch.topk(voltage, k, dim=1, sorted=False).indices
                winners_mask = torch.zeros_like(eligible).scatter_(1, indices, True)
                emitted = eligible & winners_mask
            if hidden_refractory_steps > 0:
                can_fire_at.masked_fill_(emitted, time_index + hidden_refractory_steps + 1)
            spikes = emitted.to(h.dtype)
            next_voltage = voltage - hidden_threshold * spikes
        if reset_suppressed:
            next_voltage = next_voltage.masked_fill(eligible & ~emitted, 0.0)
        has_hid_sp = (spikes != 0).any(dim=1)
        if post_onset_hops > 0:
            first_onset = active & has_hid_sp & (onset_steps < 0)
            onset_steps = torch.where(first_onset, torch.full_like(onset_steps, time_index), onset_steps)
            next_voltage = torch.where(has_hid_sp[:, None], torch.zeros_like(next_voltage), next_voltage)
        hidden_membrane = torch.where(active_column, next_voltage, hidden_membrane)
        hidden_count.add_(spikes)
        if training or record_spikes:
            hidden_spikes[time_index] = spikes

        # Fresh hidden spikes from THIS timestep are the sole output pre events.
        pre_trace = torch.where(active_column, pre_trace * pre_decay + spikes, pre_trace)
        if out_urgency_hold > 0.0:
            urgency_decay = torch.where((pre_seen & active)[:, None], urgency_decay * 0.5, urgency_decay)
        if out_conflict_margin > 0.0:
            conflict_decay = torch.where((pre_seen & active)[:, None], conflict_decay * 0.5, conflict_decay)
        pre_seen.logical_or_((spikes != 0).any(dim=1))
        current = F.linear(spikes, output_weight) / output_divisor
        if out_lateral_inh > 0.0:
            current = current - out_lateral_inh * current.clamp_min(0.0).mean(dim=1, keepdim=True)
        if out_syn_beta > 0.0:
            out_syn_current = torch.where(
                active_column,
                out_syn_current * out_syn_beta + (1.0 - out_syn_beta) * current,
                out_syn_current,
            )
            current = out_syn_current
        if training and noise_std > 0.0:
            current = current + torch.randn_like(current) * noise_std * (pre_seen & active)[:, None]
        voltage = output_membrane * output_decay + current
        invalid.logical_or_(~torch.isfinite(voltage).all())
        if out_urgency_hold > 0.0:
            eff_out_threshold_t = output_threshold * (1.0 + out_urgency_hold * urgency_decay)
            emitted_output = (voltage >= eff_out_threshold_t) & active_column
        else:
            eff_out_threshold_t = h.new_full((1, 1), output_threshold)
            emitted_output = (voltage >= output_threshold) & active_column
        if out_conflict_margin > 0.0 and time_index < steps - 1 and output_width >= 2:
            top2_c = torch.topk(voltage, 2, dim=1, sorted=True).values
            c_gap = top2_c[:, 0] - top2_c[:, 1]
            req_gap = output_threshold * out_conflict_margin * conflict_decay[:, 0]
            conflict_veto = (c_gap < req_gap)[:, None]
            emitted_output = emitted_output & (~conflict_veto)
        if post_onset_hops > 0 and time_index < steps - 1:
            delib_ready = (onset_steps >= 0) & ((time_index - onset_steps) >= post_onset_hops)
            emitted_output = emitted_output & delib_ready[:, None]
        else:
            delib_ready = active
        output_event = emitted_output.to(h.dtype)
        output_membrane = torch.where(active_column, voltage - eff_out_threshold_t * output_event, output_membrane)
        output_count.add_(output_event)
        first_steps = torch.where(emitted_output & (first_steps == steps), time_index, first_steps)
        if out_spike_target <= 1:
            new_decision = active & emitted_output.any(dim=1)
            candidate_voltages = voltage.masked_fill(~emitted_output, float("-inf"))
            winners = candidate_voltages.argmax(dim=1)
            eval_voltages = voltage
            tie_mask = emitted_output
        else:
            reached_m = emitted_output & (output_count >= float(out_spike_target))
            primary_dec = active & reached_m.any(dim=1)
            if time_index == steps - 1:
                fallback_dec = active & (~primary_dec) & (output_count.sum(dim=1) > 0.0)
                new_decision = primary_dec | fallback_dec
            else:
                new_decision = primary_dec
            elig_cls = torch.where(primary_dec[:, None], reached_m, output_count > 0.0)
            eval_voltages = output_count * output_threshold + output_membrane
            candidate_voltages = (output_count * 100.0 + output_membrane).masked_fill(~elig_cls, float("-inf"))
            winners = candidate_voltages.argmax(dim=1)
            tie_mask = elig_cls
        if track_rival and bool(new_decision.any()) and output_width >= 2:
            top2 = torch.topk(eval_voltages, 2, dim=1, sorted=True)
            top2_v = top2.values
            gap = (top2_v[:, 0] - top2_v[:, 1]).clamp_min(0.0)
            decision_rival_gap = torch.where(new_decision, gap, decision_rival_gap)
            if track_rival1:
                top2_i = top2.indices
                rival_i = torch.where(top2_i[:, 0] == winners, top2_i[:, 1], top2_i[:, 0])
                rival_v = torch.where(top2_i[:, 0] == winners, top2_v[:, 1], top2_v[:, 0])
                decision_rival_idx = torch.where(new_decision, rival_i, decision_rival_idx)
                decision_rival_v = torch.where(new_decision, rival_v, decision_rival_v)
            if out_d2_surround > 0.0:
                decision_voltages = torch.where(new_decision[:, None], eval_voltages, decision_voltages)
        predictions = torch.where(new_decision, winners, predictions)
        decision_steps = torch.where(new_decision, time_index, decision_steps)
        ties.logical_or_(new_decision & (tie_mask.sum(dim=1) > 1))
        top_voltage = candidate_voltages.max(dim=1, keepdim=True).values
        exact = ((candidate_voltages == top_voltage) & tie_mask).sum(dim=1) > 1
        exact_ties.logical_or_(new_decision & exact)
        eligibility_at_decision = torch.where(new_decision[:, None], pre_trace, eligibility_at_decision)
        if post_onset_hops > 0 and time_index == steps - 1:
            still_silent = active & (~new_decision)
            if bool(still_silent.any()):
                if track_rival1 and output_width >= 1:
                    best_v_s, best_c_s = voltage.max(dim=1)
                    decision_rival_idx = torch.where(still_silent, best_c_s, decision_rival_idx)
                    decision_rival_v = torch.where(still_silent, best_v_s, decision_rival_v)
                if out_d2_surround > 0.0:
                    decision_voltages = torch.where(still_silent[:, None], voltage, decision_voltages)
                eligibility_at_decision = torch.where(still_silent[:, None], pre_trace, eligibility_at_decision)
        active = active & ~new_decision
        # An emitted hidden event is offered to feedback on the NEXT step only;
        # samples that just decided discard that pending event immediately.
        previous_hidden_spikes = spikes * active[:, None]
        if record_spikes:
            output_spikes[time_index] = output_event
        simulated_steps = time_index + 1

    # Reward occurs at the end of the configured window, even if all samples
    # decided earlier. No extra encoder/neuron/trace simulation is performed.
    reward_tail_steps = (steps - 1 - decision_steps).clamp_min(0)
    tail_factor = torch.pow(eligibility_decay, reward_tail_steps.to(h.dtype))
    eligibility = eligibility_at_decision * tail_factor[:, None]
    return {
        "input_sum": input_sum, "hidden_count": hidden_count,
        "output_count": output_count, "candidate_count": candidate_count,
        "hidden_membrane": hidden_membrane, "output_membrane": output_membrane,
        "invalid": invalid, "predictions": predictions, "decision_steps": decision_steps,
        "first_steps": first_steps, "ties": ties, "exact_ties": exact_ties,
        "eligibility": eligibility, "eligibility_at_decision": eligibility_at_decision,
        "effective_steps": effective_steps, "active": active, "phase": phase,
        "pre_trace": pre_trace, "input_spikes": input_spikes,
        "hidden_spikes": hidden_spikes, "output_spikes": output_spikes,
        "simulated_steps": torch.tensor(simulated_steps, device=h.device),
        "recurrent_pre_spikes": recurrent_pre_spikes,
        "recurrent_pre_sum": recurrent_pre_sum,
        "recurrent_current_abs_sum": recurrent_current_abs_sum,
        "nonzero_recurrent_steps": nonzero_recurrent_steps,
        "previous_hidden_spikes": previous_hidden_spikes,
        "decision_rival_gap": decision_rival_gap,
        "decision_rival_idx": decision_rival_idx,
        "decision_rival_v": decision_rival_v,
        "decision_voltages": decision_voltages,
        "last_rec_v": last_rec_v,
        "last_step_v": last_step_v,
    }


_loop_script = torch.jit.script(_loop_reference)


class BioNormSNN(nn.Module):
    """逐样本多时间步脉冲仿真，逐 batch 局部 Hebb 更新，无跨批次神经状态。"""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.num_hidden = len(cfg.hidden_dims)
        self.num_layers = self.num_hidden + 1
        dims = [cfg.input_dim] + cfg.hidden_dims + [cfg.num_classes]
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1], bias=False) for i in range(self.num_layers)
        ])
        self.current_k_wta_sparsities = list(cfg.k_wta_sparsities)
        self.sparsity_recovering = False
        self.norm_modes = list(cfg.norm_modes)
        for index, layer in enumerate(self.layers):
            layer.register_buffer("l1_budget", torch.zeros(layer.out_features))
            if index < self.num_hidden:
                layer.register_buffer("activity_ema", torch.zeros(layer.out_features))
                layer.register_buffer("activity_ema_initialized", torch.tensor(False))
        self.reset_parameters()
        self.recurrent_layer = nn.Linear(cfg.hidden_dims[0], cfg.hidden_dims[0], bias=False)
        self.recurrent_layer.register_buffer("l1_budget", torch.zeros(cfg.hidden_dims[0]))
        self._reset_recurrent_parameters()
        self.requires_grad_(False)
        self.reset_hebb_monitor()

    def _port_slices(self):
        rho = self.cfg.port_split_frac
        if rho <= 0.0:
            return None, None
        h_dim = self.cfg.hidden_dims[0]
        n_spec = int(round(h_dim * rho))
        if n_spec <= 0 or 2 * n_spec >= h_dim:
            return None, None
        return slice(h_dim - 2 * n_spec, h_dim - n_spec), slice(h_dim - n_spec, h_dim)

    @torch.no_grad()
    def reset_parameters(self):
        in_only_sl, out_only_sl = self._port_slices()
        for index, layer in enumerate(self.layers):
            bound = math.sqrt(3.0) * self.cfg.init_weight_scale / math.sqrt(layer.in_features)
            nn.init.uniform_(layer.weight, 0.0 if index < self.num_hidden else -bound, bound)
            if index == self.num_hidden and self.cfg.output_rule == "first_spike_rstdp":
                # 保留原 uniform(-bound,bound) 的符号，不增加随机采样。
                # 同 seed 的隐藏层、反馈层及其后续 RNG 状态完全不变。
                layer.weight.clamp_(self.cfg.rstdp_weight_min, self.cfg.rstdp_weight_max)
            if index == 0 and out_only_sl is not None:
                layer.weight[out_only_sl, :] = 0.0
            elif index == self.num_hidden and in_only_sl is not None:
                layer.weight[:, in_only_sl] = 0.0
            layer.l1_budget.copy_(layer.weight.abs().sum(dim=1) * self.cfg.l1_budget_multipliers[index])
            if index < self.num_hidden:
                layer.activity_ema.zero_()
                layer.activity_ema_initialized.fill_(False)

        if hasattr(self, "recurrent_layer"):
            self._reset_recurrent_parameters()

    @torch.no_grad()
    def _reset_recurrent_parameters(self):
        bound = math.sqrt(3.0) * self.cfg.recurrent_init_scale / math.sqrt(self.cfg.hidden_dims[0])
        nn.init.uniform_(self.recurrent_layer.weight, 0.0, bound)
        if not self.cfg.recurrent_allow_self_connections:
            self.recurrent_layer.weight.fill_diagonal_(0.0)
        self.recurrent_layer.l1_budget.copy_(self.recurrent_layer.weight.abs().sum(dim=1))

    @torch.no_grad()
    def set_norm_modes(self, modes, reset_activity_ema=True):
        """切换机制而不重置权重/预算；默认重启 EMA，加载时不覆盖已存 EMA。"""
        self.norm_modes = validate_norm_modes(modes, self.num_hidden)
        self.cfg.norm_modes = list(self.norm_modes)
        if reset_activity_ema:
            for layer in self.layers[:self.num_hidden]:
                layer.activity_ema.zero_()
                layer.activity_ema_initialized.fill_(False)

    def get_extra_state(self):
        return {
            "format": HISTORY_FORMAT,
            "recurrent_feedback_delay_steps": self.cfg.recurrent_feedback_delay_steps,
            "recurrent_allow_self_connections": self.cfg.recurrent_allow_self_connections,
            "recurrent_rule": self.cfg.recurrent_rule,
            "recurrent_normalization": self.cfg.recurrent_normalization,
            "output_rule": self.cfg.output_rule,
            "current_k_wta_sparsities": list(self.current_k_wta_sparsities),
            "sparsity_recovering": self.sparsity_recovering,
            "norm_modes": list(self.norm_modes),
        }

    def set_extra_state(self, state):
        accepted_formats = {HISTORY_FORMAT}
        if self.cfg.output_rule == "legacy":
            accepted_formats.add("mnist_snn_bio_norm_v1")
        if state.get("format") not in accepted_formats:
            raise ValueError("checkpoint 格式与当前输出规则不兼容")
        if state.get("output_rule", "legacy") != self.cfg.output_rule:
            raise ValueError("checkpoint output_rule 与当前模型不同，禁止混用 legacy 与 first_spike_rstdp")
        self.set_k_wta_sparsities(state["current_k_wta_sparsities"])
        self.sparsity_recovering = bool(state["sparsity_recovering"])
        self.set_norm_modes(state["norm_modes"], reset_activity_ema=False)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # 提前检查，避免在 set_extra_state 报错前已经部分覆写权重。
        state = state_dict.get("_extra_state")
        if state is None or state.get("format") != HISTORY_FORMAT:
            raise ValueError("checkpoint must have the single-hidden-feedback500-signed format")
        if state.get("output_rule") != self.cfg.output_rule:
            raise ValueError("checkpoint output_rule differs from current model")
        for key in ("recurrent_feedback_delay_steps", "recurrent_allow_self_connections", "recurrent_rule", "recurrent_normalization"):
            if state.get(key) != getattr(self.cfg, key):
                raise ValueError(f"checkpoint recurrence policy differs: {key}")
        expected_state = self.state_dict()
        if strict and set(state_dict) != set(expected_state):
            raise ValueError("checkpoint has missing or unexpected independent weight/buffer keys")
        incoming_recurrent = state_dict.get("recurrent_layer.weight")
        if (not self.cfg.recurrent_allow_self_connections and torch.is_tensor(incoming_recurrent)
                and incoming_recurrent.ndim == 2 and bool(incoming_recurrent.diag().ne(0).any())):
            raise ValueError("checkpoint has forbidden recurrent self-connections")
        for name, expected in expected_state.items():
            if torch.is_tensor(expected) and name in state_dict:
                incoming = state_dict[name]
                if not torch.is_tensor(incoming) or incoming.shape != expected.shape:
                    raise ValueError(f"checkpoint shape mismatch: {name}")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def set_k_wta_sparsities(self, values):
        if len(values) != self.num_hidden:
            raise ValueError("k-WTA 参数长度不匹配")
        self.current_k_wta_sparsities = [
            float(np.clip(v, lo, 1.0)) for v, lo in zip(values, self.cfg.min_k_wta_sparsities)
        ]

    @torch.no_grad()
    def forward(self, x, return_details=False, record_spikes=False):
        return self._forward_loop(x, return_details, record_spikes,
                                  scripted=self.cfg.forward_backend == "script")

    @torch.no_grad()
    def forward_reference(self, x, return_details=False, record_spikes=False):
        """Uncompiled reference with the same RNG order and diagnostic API."""
        return self._forward_loop(x, return_details, record_spikes, scripted=False)

    @torch.no_grad()
    def _forward_first_spike(self, x, return_details=False, record_spikes=False):
        return self.forward(x, return_details, record_spikes)

    def _forward_loop(self, x, return_details, record_spikes, scripted):
        if record_spikes and not return_details:
            raise ValueError("record_spikes=True requires return_details=True")
        if x.ndim == 0:
            raise ValueError("input must be a vector, image or batch")
        if x.numel() == self.cfg.input_dim:
            h = x.reshape(1, self.cfg.input_dim)
        elif x.ndim >= 2:
            h = x.flatten(start_dim=1)
        else:
            raise ValueError("input has incorrect number of elements")
        if h.shape[1] != self.cfg.input_dim or h.shape[0] == 0:
            raise ValueError("input must be a nonempty batch with input_dim features")
        h = h.to(dtype=self.layers[0].weight.dtype) * self.cfg.input_scale
        if not torch.isfinite(h).all() or (h < 0).any():
            raise ValueError("SNN input must be finite and nonnegative")
        cfg = self.cfg
        if not 1 <= cfg.num_steps <= 64:
            raise ValueError("num_steps must remain in [1,64]")
        encoding = cfg.input_encoding if self.training else cfg.eval_input_encoding
        core = _loop_script if scripted else _loop_reference
        k_cur = kwta_count(cfg.hidden_dims[0], self.current_k_wta_sparsities[0], cfg.kwta_count_mode)
        rec_div = math.sqrt(cfg.hidden_dims[0]) if cfg.recurrent_scale_by_sqrt_fan_in else 1.0
        if cfg.rec_sqrt_k_scale > 0.0 and cfg.recurrent_scale_by_sqrt_fan_in:
            rec_div = rec_div * ((float(k_cur) / float(cfg.hidden_dims[0])) ** (0.5 * cfg.rec_sqrt_k_scale))
        result = core(
            h, self.layers[0].weight, self.layers[1].weight,
            self.recurrent_layer.weight,
            rec_div,
            cfg.lif_decays[0], cfg.lif_decays[1], cfg.lif_thresholds[0], cfg.lif_thresholds[1],
            math.sqrt(cfg.input_dim) if cfg.scale_linear_by_sqrt_fan_in else 1.0,
            math.sqrt(cfg.hidden_dims[0]) if cfg.scale_linear_by_sqrt_fan_in else 1.0,
            k_cur,
            cfg.num_steps, encoding, cfg.kwta_reset_suppressed, self.training, cfg.output_noise_std,
            math.exp(-cfg.time_step_ms / cfg.rstdp_tau_pre_ms),
            math.exp(-cfg.time_step_ms / cfg.rstdp_tau_elig_ms), record_spikes, cfg.recurrent_forward_enabled,
            cfg.hidden_refractory_steps, cfg.hidden_adapt_jump, cfg.hidden_adapt_decay, cfg.out_syn_beta,
            cfg.out_lateral_inh, cfg.rec_apical_gain, cfg.rec_lateral_inh, cfg.rpe_rival_tau, cfg.out_rival_ltd,
            cfg.out_d2_surround, cfg.rec_apical_sat, cfg.rec_surprise_boost, cfg.out_urgency_hold,
            cfg.ff_std_drop, cfg.ff_std_floor, cfg.out_spike_target, cfg.max_recurrent_hops,
            cfg.port_split_frac, cfg.port_rec_thr_scale, cfg.out_conflict_margin, cfg.post_onset_hops,
        )
        if bool(result["invalid"]) or not torch.isfinite(result["eligibility"]).all():
            raise FloatingPointError("loop membrane or eligibility contains NaN/Inf")
        denom = result["effective_steps"].to(h.dtype)[:, None]
        input_rate = result["input_sum"] / denom
        hidden_rate = result["hidden_count"] / denom
        output_rate = result["output_count"] / denom
        pred = result["predictions"]
        scores = (cfg.num_steps - result["first_steps"]).to(h.dtype)
        bonus = torch.zeros_like(scores)
        bonus.scatter_(1, pred.clamp_min(0)[:, None], (pred >= 0).to(h.dtype)[:, None] * 0.25)
        logits = (scores + bonus) / cfg.readout_temperature
        if not torch.isfinite(logits).all():
            raise FloatingPointError("loop logits contain NaN/Inf")
        probs = F.softmax(logits, dim=1)
        if not return_details:
            return probs
        details = {
            "logits": logits, "probs": probs, "predictions": pred,
            "first_spike_steps": result["first_steps"], "decision_steps": result["decision_steps"],
            "decision_eligibility": result["eligibility"],
            "decision_eligibility_at_decision": result["eligibility_at_decision"],
            "first_spike_ties": result["ties"], "first_spike_exact_ties": result["exact_ties"],
            "pre": [input_rate, hidden_rate], "hidden": [hidden_rate],
            "raw_hidden": [result["candidate_count"] / denom],
            "input_rates": input_rate, "output_rates": output_rate,
            "spike_counts": [result["hidden_count"], result["output_count"]],
            "final_membranes": [result["hidden_membrane"], result["output_membrane"]],
            "effective_steps": result["effective_steps"],
            "simulated_steps": int(result["simulated_steps"]),
            "active_mask": result["active"], "final_input_phase": result["phase"],
            "final_pre_trace": result["pre_trace"],
            "activity_rate_denominator": cfg.activity_rate_denominator,
            "reward_timing": cfg.reward_timing, "num_steps": cfg.num_steps, "encoding": encoding,
            "recurrent_pre_rates": result["recurrent_pre_sum"] / denom,
            "nonzero_recurrent_steps": result["nonzero_recurrent_steps"],
            "recurrent_mean_abs_current": result["recurrent_current_abs_sum"] / (denom[:, 0] * cfg.hidden_dims[0]),
            "final_previous_hidden_spikes": result["previous_hidden_spikes"],
            "recurrent_feedback_delay_steps": cfg.recurrent_feedback_delay_steps,
            "recurrent_normalization": cfg.recurrent_normalization,
            "decision_rival_gap": result["decision_rival_gap"],
            "decision_rival_idx": result["decision_rival_idx"],
            "decision_rival_v": result["decision_rival_v"],
            "decision_voltages": result["decision_voltages"],
            "last_rec_v": result["last_rec_v"],
            "last_step_v": result["last_step_v"],
        }
        if self.training or record_spikes:
            details["recurrent_pre_spikes"] = result["recurrent_pre_spikes"]
            details["recurrent_post_spikes"] = result["hidden_spikes"]
        if record_spikes:
            details["spike_trains"] = [result["input_spikes"], result["hidden_spikes"], result["output_spikes"]]
        return details

    @torch.no_grad()
    def predict(self, x):
        """沿用当前训练/评估模式；确定性推理请先 model.eval()。"""
        if self.cfg.output_rule == "first_spike_rstdp":
            return self(x, return_details=True)["predictions"]
        return self(x).argmax(dim=1)

    def learning_rates(self, epoch_index):
        factor = (
            self.cfg.lr_decay_gamma ** (epoch_index // self.cfg.lr_decay_every)
            if self.cfg.lr_decay_every else 1.0
        )
        return [lr * factor for lr in self.cfg.lrs]

    def reset_hebb_monitor(self):
        self.hebb_monitor = [
            {"steps": 0, "learning_abs_sum": 0.0, "stabilization_abs_sum": 0.0,
             "update_abs_sum": 0.0, "relative_update_mean_sum": 0.0,
             "relative_update_max": 0.0}
            for _ in self.layers
        ]
        self.recurrent_hebb_monitor = {
            "steps": 0, "learning_abs_sum": 0.0, "stabilization_abs_sum": 0.0,
            "update_abs_sum": 0.0, "relative_update_mean_sum": 0.0, "relative_update_max": 0.0,
        }

    def recurrent_learning_rate(self, epoch_index):
        factor = (self.cfg.lr_decay_gamma ** (epoch_index // self.cfg.lr_decay_every)
                  if self.cfg.lr_decay_every else 1.0)
        return self.cfg.recurrent_lr * factor

    @torch.no_grad()
    def _soft_l1(self, candidate, budget, only_above=False):
        """乘法资源预算；限幅的是单步 log 缩放量，不是权重或范数硬裁剪。"""
        total = candidate.abs().sum(dim=1)
        if not torch.isfinite(total).all():
            raise FloatingPointError("L1 资源总量出现 NaN/Inf；请降低学习率")
        log_ratio = budget.clamp_min(1e-12).log() - (total + 1e-12).log()
        if only_above:
            log_ratio = torch.where(total > budget, log_ratio.clamp_max(0), torch.zeros_like(log_ratio))
        log_factor = (self.cfg.l1_strength * log_ratio).clamp(
            -self.cfg.max_norm_log_step, self.cfg.max_norm_log_step
        )
        # 零行乘以有限正数仍为零，不能凭空产生方向或“复活”零神经元。
        return candidate * log_factor.exp()[:, None]

    @torch.no_grad()
    def _apply_stabilization(self, index, candidate, raw_hidden):
        mode, layer = self.norm_modes[index], self.layers[index]
        if mode == "fixed_l2":
            norms = candidate.norm(dim=1, keepdim=True)
            if not torch.isfinite(norms).all():
                raise FloatingPointError("L2 范数出现 NaN/Inf；请降低学习率")
            return candidate * (self.cfg.l2_targets[index] / norms.clamp_min(1e-12))
        if mode == "soft_l1":
            return self._soft_l1(candidate, layer.l1_budget)
        if mode in ("synaptic_scaling", "hybrid"):
            # 采样 k-WTA 前的阈上候选时间比例，每个神经元独立统计，包含所有样本。
            measured = raw_hidden.mean(dim=0)
            if bool(layer.activity_ema_initialized):
                beta = self.cfg.activity_ema_beta
                ema = beta * layer.activity_ema + (1.0 - beta) * measured
            else:
                ema = measured
            if not torch.isfinite(ema).all():
                raise FloatingPointError("活动 EMA 出现 NaN/Inf；请检查输入或降低学习率")
            target = self.cfg.homeo_activity_targets[index]
            log_factor = (self.cfg.homeo_lr * ((target - ema) / target)).clamp(
                -self.cfg.max_homeo_log_step, self.cfg.max_homeo_log_step
            )
            scaled = candidate * log_factor.exp()[:, None]
            if mode == "hybrid":
                cap = layer.l1_budget * self.cfg.hybrid_budget_cap_multiplier
                scaled = self._soft_l1(scaled, cap, only_above=True)
            if not torch.isfinite(scaled).all():
                raise FloatingPointError("活动稳态缩放出现 NaN/Inf；请降低学习率")
            layer.activity_ema.copy_(ema)
            layer.activity_ema_initialized.fill_(True)
            return scaled
        return candidate  # none，或已在局部更新中应用阻尼的 oja

    @torch.no_grad()
    def feedforward_update(self, details, targets, epoch_index):
        """仿真只做一次；各样本以首发停止前的有效步数计算 pre/post 均值。

        隐藏层只接收正确样本正奖励；输出胜者接收正确正奖励或错误负奖励。
        错误且资格有效时，显式 boost 可增强真实类别输出行；不改变隐藏层奖励。
        固定范数/预算/活动稳态可在没有正确样本时生效，且与奖励门控独立。
        学习率为 0 则整层冻结，不更新权重或该层 EMA。
        """
        if not self.training:
            raise RuntimeError("更新只能在 model.train() 模式执行")
        probs = details["probs"]
        pred = details.get("predictions")
        if pred is None:
            if self.cfg.output_rule == "first_spike_rstdp":
                raise ValueError("first_spike_rstdp 更新需要显式 predictions；不可从概率回推静默预测")
            pred = probs.argmax(dim=1)
        correct = (pred >= 0) & (pred == targets)
        wrong = ~correct
        if self.cfg.in_err_ach > 0.0:
            hidden_mod = torch.where(
                correct,
                probs.new_full((), self.cfg.global_reward_pos),
                probs.new_full((), self.cfg.in_err_ach * self.cfg.global_reward_pos),
            )
        else:
            hidden_mod = correct.to(probs.dtype) * self.cfg.global_reward_pos
        class_mod = None
        if self.cfg.output_rule == "legacy":
            class_mod = torch.zeros_like(probs)
            rows = torch.arange(probs.shape[0], device=probs.device)
            class_mod[rows[correct], targets[correct]] += self.cfg.global_reward_pos
            class_mod[rows[wrong], pred[wrong]] -= self.cfg.global_reward_neg * self.cfg.wrong_class_suppress
            class_mod[rows[wrong], targets[wrong]] += self.cfg.correct_class_boost_on_error
        posts = details["hidden"] + [probs]
        coefficient = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        lrs_this_step = self.learning_rates(epoch_index)
        if self.cfg.rpe_rival_tau > 0.0 and pred.shape[0] == 1 and bool(correct.all()):
            gap = float(details["decision_rival_gap"][0].item())
            rpe_scale = max(self.cfg.rpe_min_floor, math.exp(-gap / self.cfg.rpe_rival_tau))
            lrs_this_step = [lr * rpe_scale for lr in lrs_this_step]
        for index, (layer, pre, post, lr, beta) in enumerate(zip(
            self.layers, details["pre"], posts, lrs_this_step, self.cfg.oja_betas
        )):
            if lr == 0:
                continue
            if index == self.num_hidden and self.cfg.output_rule == "first_spike_rstdp":
                self._update_first_spike_output(details, targets, lr, beta, coefficient)
                continue
            mod = class_mod if index == self.num_hidden else hidden_mod
            result = oja_delta(pre, post, mod, layer.weight, beta, coefficient)
            if result is None:
                hebb = torch.zeros_like(layer.weight)
                delta = hebb
            else:
                oja, hebb, _ = result
                delta = oja if self.norm_modes[index] == "oja" else hebb
            if index == 0 and self.cfg.in_winner_spec > 0.0 and pred.shape[0] == 1:
                act_m = post[0] > 0
                if self.cfg.port_split_frac > 0.0:
                    _, oo_sl = self._port_slices()
                    if oo_sl is not None:
                        act_m = act_m.clone()
                        act_m[oo_sl] = False
                spec_vec = torch.ones((layer.weight.shape[0],), dtype=layer.weight.dtype, device=layer.weight.device)
                if bool(act_m.any()):
                    lsv_all = details["last_step_v"][0]
                    max_hc_v = float(lsv_all[act_m].max().item())
                    rel_v = (lsv_all / max_hc_v).clamp_min(0.0) if max_hc_v > 1e-6 else torch.ones_like(lsv_all)
                    r2 = rel_v * rel_v
                    spec_vec = torch.where(act_m, (1.0 - self.cfg.in_winner_spec) + self.cfg.in_winner_spec * (r2 * r2), spec_vec)
                lr_eff = lr * spec_vec[:, None]
            else:
                lr_eff = lr
            learning_change = hebb * lr_eff
            candidate = layer.weight + delta * lr_eff
            if not (
                torch.isfinite(hebb).all() and torch.isfinite(delta).all()
                and torch.isfinite(candidate).all()
            ):
                raise FloatingPointError(
                    f"第 {index + 1} 层学习项出现 NaN/Inf：lr={lr}, mode={self.norm_modes[index]}。"
                    "请减小学习率；不会隐式切换其他稳定机制。"
                )
            raw = details["raw_hidden"][index] if index < self.num_hidden else None
            candidate = self._apply_stabilization(index, candidate, raw)
            if not torch.isfinite(candidate).all():
                raise FloatingPointError(f"第 {index + 1} 层稳定项出现 NaN/Inf，请减小更新幅度")
            change = candidate - layer.weight
            stabilization_change = change - learning_change
            if self.cfg.monitor_hebb_balance:
                relative = change.norm(dim=1) / layer.weight.norm(dim=1).clamp_min(1e-12)
                if not torch.isfinite(relative).all():
                    raise FloatingPointError("相对更新幅度出现 NaN/Inf，请降低学习率")
                row = self.hebb_monitor[index]
                row["steps"] += 1
                row["learning_abs_sum"] += float(learning_change.abs().mean())
                row["stabilization_abs_sum"] += float(stabilization_change.abs().mean())
                row["update_abs_sum"] += float(change.abs().mean())
                row["relative_update_mean_sum"] += float(relative.mean())
                row["relative_update_max"] = max(row["relative_update_max"], float(relative.max()))
            layer.weight.copy_(candidate)
            if index == 0 and self.cfg.port_split_frac > 0.0:
                _, out_only_sl = self._port_slices()
                if out_only_sl is not None:
                    layer.weight[out_only_sl, :] = 0.0
        self._update_recurrent(details, targets, epoch_index)

    @torch.no_grad()
    def _apply_recurrent_error_apical(self, details, targets, lr, row_factors=None):
        """Local three-factor broadcast class-error apical plasticity on W_rec for wrong/silent samples."""
        pred = details["predictions"]
        if len(pred) != 1 or self.cfg.rec_err_apical <= 0.0:
            return
        used_steps = int(details["simulated_steps"])
        if used_steps < 2:
            return
        pre_seq = details["recurrent_pre_spikes"][:used_steps, 0]
        post_seq = details["recurrent_post_spikes"][:used_steps, 0]
        active_t = pre_seq.ne(0).any(dim=1)
        if not bool(active_t.any()):
            return
        err = pre_seq.new_zeros((self.cfg.num_classes,))
        y_t = int(targets[0].item())
        p_h = int(pred[0].item())
        err[y_t] = 1.0
        if 0 <= p_h < self.cfg.num_classes and p_h != y_t:
            err[p_h] = -1.0
        apical = self.layers[-1].weight.t() @ err
        amax = float(apical.abs().max().item())
        if amax <= 1e-8:
            return
        apical_n = apical / amax
        pre_act = pre_seq[active_t]
        post_act = post_seq[active_t]
        recruit = torch.zeros_like(apical_n)
        if self.cfg.rec_err_recruit > 0.0:
            k_rec = kwta_count(self.cfg.hidden_dims[0], self.current_k_wta_sparsities[0], self.cfg.kwta_count_mode)
            basal_drive = (self.layers[0].weight @ details["input_rates"][0]).clamp_min(0.0)
            bmax = float(basal_drive.max().item())
            if bmax > 1e-8:
                basal_gate = 0.15 + 0.85 * (basal_drive / bmax)
                _, out_only_sl = self._port_slices()
                if out_only_sl is not None:
                    basal_gate[out_only_sl] = 1.0
            else:
                basal_gate = torch.ones_like(apical_n)
            top_v, top_i = torch.topk(apical_n.clamp_min(0.0) * basal_gate, k_rec)
            recruit.scatter_(0, top_i, top_v)
        teach = post_act * apical_n[None, :] + self.cfg.rec_err_recruit * recruit[None, :] * (1.0 - post_act)
        rows = teach.ne(0).any(dim=0).nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        eff_len = max(1.0, float(details["effective_steps"][0].item()))
        step_w = (1.0 / eff_len) * self.cfg.global_reward_pos
        teach_sel = teach.index_select(1, rows)
        coefficient = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        hebb_err = coefficient * ((teach_sel * step_w).T @ pre_act)
        cur_w = self.recurrent_layer.weight.index_select(0, rows)
        damp_rate = (teach_sel.square() * step_w).sum(dim=0)
        damp_err = coefficient * self.cfg.recurrent_oja_beta * damp_rate[:, None] * cur_w
        eff_lr = lr * self.cfg.rec_err_apical
        if self.cfg.rec_ne_boost > 0.0:
            eff_lr = eff_lr * (1.0 + self.cfg.rec_ne_boost)
        rf = row_factors.index_select(0, rows) if row_factors is not None else 1.0
        cand = cur_w + (eff_lr * rf) * (hebb_err - damp_err)
        cand = cand.clamp(-self.cfg.rec_signed_limit, self.cfg.rstdp_weight_max)
        if not self.cfg.recurrent_allow_self_connections:
            cand[torch.arange(rows.numel(), device=rows.device), rows] = 0.0
        if not torch.isfinite(cand).all():
            raise FloatingPointError("Recurrent apical error update contains NaN/Inf")
        self.recurrent_layer.weight.index_copy_(0, rows, cand)
        if self.cfg.rec_homeo_floor > 0.0:
            rw = self.recurrent_layer.weight
            row_l1 = rw.abs().sum(dim=1)
            floor_target = self.recurrent_layer.l1_budget * self.cfg.rec_homeo_floor
            need_boost = row_l1 < floor_target
            if bool(need_boost.any()):
                log_ratio = (floor_target.clamp_min(1e-12).log() - (row_l1 + 1e-12).log()).clamp(0.0, 2.0)
                scale = torch.where(need_boost, (0.025 * log_ratio).exp(), torch.ones_like(row_l1))
                rw.mul_(scale[:, None])
                if not self.cfg.recurrent_allow_self_connections:
                    rw.fill_diagonal_(0.0)

    @torch.no_grad()
    def _apply_post_onset_recurrent_plasticity(self, details, targets, lr, row_factors=None):
        """Pre-Gated 3-Factor Apical Dendritic BTSP (matching C++/CUDA fast kernels bit-for-bit)."""
        pred = details["predictions"]
        if len(pred) != 1 or lr == 0 or self.cfg.global_reward_pos == 0:
            return
        used_steps = int(details["simulated_steps"])
        if used_steps < 2:
            return
        pre_seq = details["recurrent_pre_spikes"][:used_steps, 0]
        post_seq = details["recurrent_post_spikes"][:used_steps, 0]
        active_t = pre_seq.ne(0).any(dim=1)
        if not bool(active_t.any()):
            return
        pre_act = pre_seq[active_t]
        post_act = post_seq[active_t]
        act_pre_cols = pre_act.ne(0).any(dim=0).nonzero(as_tuple=True)[0]
        if not act_pre_cols.numel():
            return

        y_t = int(targets[0].item())
        p_h = int(pred[0].item())
        is_correct = (p_h >= 0) and (p_h == y_t)
        rpe_s = 1.0
        gap_val = float(details["decision_rival_gap"][0].item()) if details["decision_rival_gap"].numel() > 0 else 0.0
        if self.cfg.rpe_rival_tau > 0.0 and is_correct:
            rpe_s = max(self.cfg.rpe_min_floor, math.exp(-gap_val / self.cfg.rpe_rival_tau))

        eff_len = max(1.0, float(details["effective_steps"][0].item()))
        coeff = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        in_only_sl, out_only_sl = self._port_slices()
        rw = self.recurrent_layer.weight
        H = self.cfg.hidden_dims[0]

        if self.cfg.rec_err_apical > 0.0:
            btsp_margin = 0.80
            need_btsp = (not is_correct) or (gap_val < btsp_margin * self.cfg.lif_thresholds[1])
            if not need_btsp:
                return
            riv_idx_det = int(details["decision_rival_idx"][0].item()) if details["decision_rival_idx"].numel() > 0 else 0
            rival = riv_idx_det if is_correct else (p_h if (0 <= p_h < self.cfg.num_classes and p_h != y_t) else riv_idx_det)
            w_out = self.layers[-1].weight
            apical = w_out[y_t].clone()
            if 0 <= rival < self.cfg.num_classes and rival != y_t:
                apical = apical - w_out[rival]
            amax = float(apical.abs().max().item())
            if amax <= 1e-8:
                return
            apical_n = apical / amax

            recruit = torch.zeros_like(apical_n)
            if self.cfg.rec_err_recruit > 0.0:
                k_cur = kwta_count(H, self.current_k_wta_sparsities[0], self.cfg.kwta_count_mode)
                r_start = out_only_sl.start if out_only_sl is not None else 0
                n_spec = (H - r_start) if out_only_sl is not None else H
                k_rec_q = min(n_spec, k_cur) if out_only_sl is not None else k_cur
                lrv = details["last_rec_v"][0] if details["last_rec_v"].numel() > 0 else torch.zeros_like(apical_n)
                cand_mask = apical_n > 0.10
                if r_start > 0:
                    cand_mask[:r_start] = False
                cand_idx = cand_mask.nonzero(as_tuple=True)[0]
                if cand_idx.numel() > 0 and k_rec_q > 0:
                    sc = lrv.index_select(0, cand_idx) + 0.05 * apical_n.index_select(0, cand_idx)
                    take_rc = min(int(cand_idx.numel()), k_rec_q)
                    order = sorted(range(int(cand_idx.numel())), key=lambda idx_i: (-float(sc[idx_i].item()), int(cand_idx[idx_i].item())))
                    chosen = cand_idx[torch.tensor(order[:take_rc], dtype=torch.long, device=rw.device)]
                    recruit.index_copy_(0, chosen, apical_n.index_select(0, chosen))

            urg_scale = 1.0 if (not is_correct) else rpe_s
            eff_lr = lr * self.cfg.rec_err_apical * urg_scale * (self.cfg.global_reward_pos / eff_len)
            if self.cfg.rec_ne_boost > 0.0:
                eff_lr = eff_lr * (1.0 + self.cfg.rec_ne_boost)
            if is_correct and self.cfg.rec_surprise_boost > 0.0:
                tau_s = self.cfg.rpe_rival_tau if self.cfg.rpe_rival_tau > 0.0 else 0.68
                eff_lr = eff_lr * (1.0 + self.cfg.rec_surprise_boost * math.exp(-gap_val / tau_s))

            tv1 = apical_n
            tv0 = self.cfg.rec_err_recruit * recruit
            teach = post_act * tv1[None, :] + (1.0 - post_act) * tv0[None, :]
            if in_only_sl is not None:
                teach[:, in_only_sl] = 0.0
            rows = teach.ne(0).any(dim=0).nonzero(as_tuple=True)[0]
            if not rows.numel():
                return

            teach_sel = teach.index_select(1, rows)
            pre_sub = pre_act.index_select(1, act_pre_cols)
            rf = row_factors.index_select(0, rows).squeeze(-1) if row_factors is not None else torch.ones((rows.numel(),), dtype=rw.dtype, device=rw.device)
            rlr = (float(eff_lr * coeff) * rf)[:, None]
            d_mat = rlr * (teach_sel.T @ pre_sub)
            abs_d_mat = rlr * (teach_sel.abs().T @ pre_sub)
            lo_lim = -self.cfg.rec_signed_limit
            hi_lim = self.cfg.rstdp_weight_max

            row_w = rw.index_select(0, rows)
            cur_w = row_w.index_select(1, act_pre_cols)
            sd = torch.where(d_mat >= 0.0, d_mat * (hi_lim - cur_w), d_mat * (cur_w - lo_lim))
            cand_sub = (cur_w + sd - (self.cfg.recurrent_oja_beta * abs_d_mat) * cur_w).clamp(lo_lim, hi_lim)
            row_w.index_copy_(1, act_pre_cols, cand_sub)
            if not self.cfg.recurrent_allow_self_connections:
                row_w[torch.arange(rows.numel(), device=rows.device), rows] = 0.0
            rw.index_copy_(0, rows, row_w)
        elif is_correct:
            eff_lr = lr * rpe_s * (self.cfg.global_reward_pos / eff_len)
            if self.cfg.rec_ne_boost > 0.0:
                eff_lr = eff_lr * (1.0 + self.cfg.rec_ne_boost)
            if self.cfg.rec_surprise_boost > 0.0:
                tau_s = self.cfg.rpe_rival_tau if self.cfg.rpe_rival_tau > 0.0 else 0.68
                eff_lr = eff_lr * (1.0 + self.cfg.rec_surprise_boost * math.exp(-gap_val / tau_s))
            rows = post_act.ne(0).any(dim=0).nonzero(as_tuple=True)[0]
            if not rows.numel():
                return
            post_sel = post_act.index_select(1, rows)
            pre_sub = pre_act.index_select(1, act_pre_cols)
            rf = row_factors.index_select(0, rows).squeeze(-1) if row_factors is not None else torch.ones((rows.numel(),), dtype=rw.dtype, device=rw.device)
            rlr = (float(eff_lr * coeff) * rf)[:, None]
            g_mat = rlr * (post_sel.T @ pre_sub)
            row_w = rw.index_select(0, rows)
            cur_w = row_w.index_select(1, act_pre_cols)
            cand_sub = torch.where(g_mat > 0.0, cur_w + g_mat - (self.cfg.recurrent_oja_beta * g_mat) * cur_w, cur_w)
            if self.cfg.rec_signed_limit > 0.0:
                cand_sub = cand_sub.clamp(-self.cfg.rec_signed_limit, self.cfg.rstdp_weight_max)
            row_w.index_copy_(1, act_pre_cols, cand_sub)
            if not self.cfg.recurrent_allow_self_connections:
                row_w[torch.arange(rows.numel(), device=rows.device), rows] = 0.0
            rw.index_copy_(0, rows, row_w)
        else:
            return

        if self.cfg.rec_homeo_floor > 0.0:
            row_l1 = rw.abs().sum(dim=1)
            floor_target = self.recurrent_layer.l1_budget * self.cfg.rec_homeo_floor
            need_boost = row_l1 < floor_target
            if bool(need_boost.any()):
                log_ratio = (floor_target.clamp_min(1e-12).log() - (row_l1 + 1e-12).log()).clamp(0.0, 2.0)
                scale = torch.where(need_boost, (0.025 * log_ratio).exp(), torch.ones_like(row_l1))
                rw.mul_(scale[:, None])
                if not self.cfg.recurrent_allow_self_connections:
                    rw.fill_diagonal_(0.0)

    @torch.no_grad()
    def _update_recurrent(self, details, targets, epoch_index):
        """Causal per-step Oja, independently gated by correct-sample reward.

        For each correctly rewarded sample s with effective length L_s:
          H_s = sum_t post_s(t) outer pre_s(t-1) / L_s
          D_s = sum_t post_s(t)^2 / L_s
        Delta = lr * coefficient * reward * mean_s(H_s - beta*D_s*Wrec).
        The mean is over rewarded samples, consistent with hidden reward gating.
        Standard Oja damping is defined even on steps with zero recurrent pre.
        No output eligibility, winner row, or true-class teaching event enters.
        """
        if not self.training:
            raise RuntimeError("recurrent updates require training mode")
        lr = self.recurrent_learning_rate(epoch_index)
        if lr == 0 or self.cfg.global_reward_pos == 0:
            return
        if self.cfg.post_onset_hops > 0:
            self._apply_post_onset_recurrent_plasticity(details, targets, lr, None)
            return
        pred = details["predictions"]
        correct = (pred >= 0) & (pred == targets)
        if not bool(correct.any()):
            if self.cfg.rec_err_apical > 0.0:
                self._apply_recurrent_error_apical(details, targets, lr, None)
            return
        pre = details["recurrent_pre_spikes"]
        post = details["recurrent_post_spikes"]
        expected_shape = (self.cfg.num_steps, len(pred), self.cfg.hidden_dims[0])
        if tuple(pre.shape) != expected_shape or tuple(post.shape) != expected_shape:
            raise ValueError("recurrent learning requires full padded causal event sequences")
        if not torch.isfinite(pre).all() or not torch.isfinite(post).all():
            raise FloatingPointError("recurrent causal event sequences contain NaN/Inf")
        # Sequences are zero after each sample's stop. Flatten t/b only after
        # weighting each sample by its own effective length, never average time
        # before forming the causal pair product.
        used_steps = details["simulated_steps"]
        pre = pre[:used_steps, correct]
        post = post[:used_steps, correct]
        has_rec_pre = bool(pre.ne(0).any())
        if self.cfg.rec_ne_boost > 0.0 and has_rec_pre:
            lr = lr * (1.0 + self.cfg.rec_ne_boost)
        if self.cfg.rec_surprise_boost > 0.0 and has_rec_pre and len(pred) == 1:
            gap = float(details["decision_rival_gap"][0].item())
            tau = self.cfg.rpe_rival_tau if self.cfg.rpe_rival_tau > 0.0 else 0.68
            lr = lr * (1.0 + self.cfg.rec_surprise_boost * math.exp(-gap / tau))
        weight = 1.0 / details["effective_steps"][correct].to(pre.dtype)
        weight = weight * (self.cfg.global_reward_pos / int(correct.sum()))
        flat_post = (post * weight[None, :, None]).reshape(-1, post.shape[-1])
        flat_pre = pre.reshape(-1, pre.shape[-1])
        coefficient = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        hebb = coefficient * (flat_post.T @ flat_pre)
        if self.cfg.rec_oja_idle_gamma != 1.0:
            has_pre = pre.ne(0).any(dim=2, keepdim=True).to(pre.dtype)
            step_scale = has_pre + self.cfg.rec_oja_idle_gamma * (1.0 - has_pre)
            damp_rate = (post.square() * step_scale * weight[None, :, None]).sum(dim=(0, 1))
        else:
            damp_rate = (post.square() * weight[None, :, None]).sum(dim=(0, 1))
        current_weight = self.recurrent_layer.weight
        damp = coefficient * self.cfg.recurrent_oja_beta * damp_rate[:, None] * current_weight
        if not self.cfg.recurrent_allow_self_connections:
            hebb.fill_diagonal_(0.0)
        learning_change = lr * hebb
        candidate = current_weight + lr * (hebb - damp)
        if self.cfg.rec_err_apical > 0.0 or self.cfg.rec_signed_limit > 0.0:
            candidate = candidate.clamp(-self.cfg.rec_signed_limit, self.cfg.rstdp_weight_max)
        if not self.cfg.recurrent_allow_self_connections:
            candidate.fill_diagonal_(0.0)
        if self.cfg.rec_homeo_floor > 0.0:
            row_l1 = candidate.abs().sum(dim=1)
            floor_target = self.recurrent_layer.l1_budget * self.cfg.rec_homeo_floor
            need_boost = row_l1 < floor_target
            if bool(need_boost.any()):
                log_ratio = (floor_target.clamp_min(1e-12).log() - (row_l1 + 1e-12).log()).clamp(0.0, 2.0)
                scale = torch.where(need_boost, (0.025 * log_ratio).exp(), torch.ones_like(row_l1))
                candidate = candidate * scale[:, None]
                if not self.cfg.recurrent_allow_self_connections:
                    candidate.fill_diagonal_(0.0)
        if not torch.isfinite(candidate).all():
            raise FloatingPointError("recurrent Hebb/Oja update contains NaN/Inf")
        change = candidate - current_weight
        if self.cfg.monitor_hebb_balance:
            relative = change.norm(dim=1) / current_weight.norm(dim=1).clamp_min(1e-12)
            if not torch.isfinite(relative).all():
                raise FloatingPointError("recurrent relative update contains NaN/Inf")
            row = self.recurrent_hebb_monitor
            row["steps"] += 1
            row["learning_abs_sum"] += float(learning_change.abs().mean())
            row["stabilization_abs_sum"] += float((change - learning_change).abs().mean())
            row["update_abs_sum"] += float(change.abs().mean())
            row["relative_update_mean_sum"] += float(relative.mean())
            row["relative_update_max"] = max(row["relative_update_max"], float(relative.max()))
        current_weight.copy_(candidate)

    @torch.no_grad()
    def _update_first_spike_output(self, details, targets, lr, beta, coefficient):
        """Decision-gated winner R-STDP with optional supervised target correction.

        The winner retains its original reward. On an eligible wrong decision,
        a positive boost additionally potentiates the true target using that
        same decision-time eligibility. This explicitly extends winner-only
        learning; it does not add a target spike or another forward pass.
        Both rows use the configured soft bounds and final hard clamp. Oja
        uses actual output rates: the nonwinning target rate is zero, so the
        correction does not fabricate target spikes or target Oja damping.
        """
        layer, cfg = self.layers[-1], self.cfg
        pred = details["predictions"]
        eligibility = details["decision_eligibility"]
        if not torch.isfinite(eligibility).all() or (eligibility < 0).any():
            raise FloatingPointError("R-STDP 决策资格必须为有限非负值")
        batch = pred.shape[0]
        valid = (pred >= 0) & (pred < cfg.num_classes)
        has_eligibility = eligibility.sum(dim=1) > 0
        correct = valid & (pred == targets)
        reward = torch.where(correct, cfg.global_reward_pos, -cfg.global_reward_neg)
        reward = reward.to(layer.weight.dtype) * (valid & has_eligibility).to(layer.weight.dtype)
        modulation = torch.zeros((batch, cfg.num_classes), dtype=layer.weight.dtype, device=layer.weight.device)
        modulation.scatter_(1, pred.clamp(0, cfg.num_classes - 1)[:, None], reward[:, None])
        target_correction = torch.zeros_like(valid)
        if cfg.correct_class_boost_on_error > 0:
            target_correction = (has_eligibility & ~correct) if cfg.post_onset_hops > 0 else (valid & has_eligibility & ~correct)
            correction_rows = torch.arange(batch, device=pred.device)[target_correction]
            modulation[correction_rows, targets[target_correction]] += cfg.correct_class_boost_on_error
        if (cfg.out_rival_ltd > 0.0 or cfg.out_d2_surround > 0.0) and batch == 1 and bool((valid & has_eligibility & correct).all()):
            win_idx = int(pred[0].item())
            rival_idx = int(details["decision_rival_idx"][0].item())
            rival_v = float(details["decision_rival_v"][0].item())
            gap = float(details["decision_rival_gap"][0].item())
            tau = cfg.rpe_rival_tau if cfg.rpe_rival_tau > 0.0 else 0.68
            surprise = math.exp(-gap / tau)
            rpe_div = max(max(1e-4, cfg.rpe_min_floor), surprise) if cfg.rpe_rival_tau > 0.0 else 1.0
            if cfg.out_rival_ltd > 0.0 and rival_v > 0.0 and rival_idx != win_idx:
                v_ratio = min(1.0, max(0.0, rival_v / cfg.lif_thresholds[1]))
                modulation[0, rival_idx] -= cfg.out_rival_ltd * (surprise / rpe_div) * v_ratio
            if cfg.out_d2_surround > 0.0:
                dv = details["decision_voltages"][0]
                thresh_out = cfg.lif_thresholds[1]
                scale_surr = cfg.out_d2_surround * (surprise / rpe_div)
                for cls_i in range(cfg.num_classes):
                    if cls_i == win_idx or (cfg.out_rival_ltd > 0.0 and cls_i == rival_idx):
                        continue
                    vc = float(dv[cls_i].item())
                    if vc > 0.0:
                        vr = min(1.0, vc / thresh_out)
                        modulation[0, cls_i] -= scale_surr * (vr * vr)
        active_rows = (modulation != 0).any(dim=0)
        if torch.is_tensor(lr):
            # Output weights are [output, hidden]; LR varies by source hidden column.
            if tuple(lr.shape) != (1, layer.weight.shape[1]):
                raise ValueError("Output LR must have shape [1, hidden3000]")
            if not bool((lr >= 0).all()):
                raise ValueError("Output LR must be nonnegative")
            if not bool((lr != 0).any()):
                return
        if not bool(active_rows.any()):
            # 无资格/无奖励时连稳定化也不做，不能凭空创造一次学习事件。
            return
        # An unmodulated row receives neither Hebb nor Oja. Preserve the dense
        # diagnostic path for monitoring, other normalization modes and batches.
        sparse_rows = batch == 1 and self.norm_modes[-1] == "oja" and not cfg.monitor_hebb_balance
        row_weight = layer.weight[active_rows] if sparse_rows else layer.weight
        selected_modulation = modulation[:, active_rows] if sparse_rows else modulation
        raw_delta = coefficient * (selected_modulation.T @ eligibility) / batch
        soft_delta = torch.where(
            raw_delta >= 0,
            raw_delta * (cfg.rstdp_weight_max - row_weight),
            raw_delta * (row_weight - cfg.rstdp_weight_min),
        )
        learning_change = soft_delta * lr
        delta = soft_delta
        if self.norm_modes[-1] == "oja":
            # Winner 输出率为 1/effective_steps；绝对奖励门控阻尼，负奖励不反转阻尼。
            post_rates = details["output_rates"]
            if sparse_rows:
                post_rates = post_rates[:, active_rows]
            damp = coefficient * beta * (selected_modulation.abs() * post_rates.square()).mean(dim=0)[:, None] * row_weight
            delta = delta - damp
        candidate = row_weight + delta * lr
        if not (torch.isfinite(raw_delta).all() and torch.isfinite(candidate).all()):
            raise FloatingPointError("R-STDP 更新出现 NaN/Inf；请减小学习率或奖励")
        active_candidate = candidate if sparse_rows else candidate[active_rows]
        mode = self.norm_modes[-1]
        if mode == "fixed_l2":
            norms = active_candidate.norm(dim=1, keepdim=True)
            if not torch.isfinite(norms).all():
                raise FloatingPointError("R-STDP 输出 L2 范数出现 NaN/Inf")
            active_candidate = active_candidate * (cfg.l2_targets[-1] / norms.clamp_min(1e-12))
        elif mode == "soft_l1":
            active_candidate = self._soft_l1(active_candidate, layer.l1_budget[active_rows])
        # 保持未活动输出逐元素不变；硬边界优先于范数/预算目标。
        bounded = active_candidate.clamp(cfg.rstdp_weight_min, cfg.rstdp_weight_max)
        if not torch.isfinite(bounded).all():
            raise FloatingPointError("R-STDP 输出稳定化出现 NaN/Inf")
        if cfg.monitor_hebb_balance:
            final_candidate = layer.weight.clone()
            final_candidate[active_rows] = bounded
            change = final_candidate - layer.weight
            relative = change.norm(dim=1) / layer.weight.norm(dim=1).clamp_min(1e-12)
            if not torch.isfinite(relative).all():
                raise FloatingPointError("R-STDP 相对更新幅度出现 NaN/Inf")
            row = self.hebb_monitor[-1]
            row["steps"] += 1
            row["learning_abs_sum"] += float(learning_change.abs().mean())
            row["stabilization_abs_sum"] += float((change - learning_change).abs().mean())
            row["update_abs_sum"] += float(change.abs().mean())
            row["relative_update_mean_sum"] += float(relative.mean())
            row["relative_update_max"] = max(row["relative_update_max"], float(relative.max()))
        layer.weight[active_rows] = bounded
        if cfg.port_split_frac > 0.0:
            in_only_sl, _ = self._port_slices()
            if in_only_sl is not None:
                layer.weight[:, in_only_sl] = 0.0
        # Plain metadata only: cumulative completed update calls/row events.
        # An active-row event counts an applied row operation, including clamp
        # saturation; it is not a claim that every row element changed.
        counts = getattr(self, "output_update_counters", None)
        if counts is None:
            counts = self.output_update_counters = {
                "successful_output_update_calls": 0,
                "active_row_update_events": 0,
                "target_correction_samples": 0,
            }
        counts["successful_output_update_calls"] += 1
        counts["active_row_update_events"] += int(active_rows.sum().item())
        counts["target_correction_samples"] += int(target_correction.sum().item())

    def get_hebb_monitor_summary(self):
        output = {}
        for index, row in enumerate(self.hebb_monitor):
            count = row["steps"]
            divisor = max(count, 1)
            output["OUT" if index == self.num_hidden else f"L{index + 1}"] = {
                "mode": self.norm_modes[index],
                "processed_batches": count,
                "mean_abs_learning": row["learning_abs_sum"] / divisor,
                "mean_abs_stabilization": row["stabilization_abs_sum"] / divisor,
                "mean_abs_applied_update": row["update_abs_sum"] / divisor,
                "mean_relative_row_update": row["relative_update_mean_sum"] / divisor,
                "max_relative_row_update": row["relative_update_max"],
            }
        row = self.recurrent_hebb_monitor
        divisor = max(row["steps"], 1)
        output["REC"] = {
            "mode": self.cfg.recurrent_rule, "processed_batches": row["steps"],
            "mean_abs_learning": row["learning_abs_sum"] / divisor,
            "mean_abs_stabilization": row["stabilization_abs_sum"] / divisor,
            "mean_abs_applied_update": row["update_abs_sum"] / divisor,
            "mean_relative_row_update": row["relative_update_mean_sum"] / divisor,
            "max_relative_row_update": row["relative_update_max"],
        }
        return output

    @torch.no_grad()
    def weight_snapshot(self):
        output = []
        for index, layer in enumerate(list(self.layers) + [self.recurrent_layer]):
            norms = layer.weight.norm(dim=1)
            l1 = layer.weight.abs().sum(dim=1)
            output.append({
                "name": ("REC" if index == self.num_layers else "OUT" if index == self.num_hidden else f"L{index + 1}"),
                "min": float(norms.min()), "mean": float(norms.mean()),
                "max": float(norms.max()), "std": float(norms.std(unbiased=False)),
                "l1_min": float(l1.min()), "l1_mean": float(l1.mean()), "l1_max": float(l1.max()),
                "l1_budget_mean": float(layer.l1_budget.mean()),
                "weight_min": float(layer.weight.min()),
                "weight_max": float(layer.weight.max()),
                "negative_fraction": float((layer.weight < 0).to(layer.weight.dtype).mean()),
            })
        return output

    @torch.no_grad()
    def activity_ema_snapshot(self):
        return [
            {
                "initialized": bool(layer.activity_ema_initialized),
                "target": self.cfg.homeo_activity_targets[index],
                "mean": float(layer.activity_ema.mean()),
                "min": float(layer.activity_ema.min()), "max": float(layer.activity_ema.max()),
                "per_neuron": layer.activity_ema.tolist(),
            }
            for index, layer in enumerate(self.layers[:self.num_hidden])
        ]


class EpochMeter:
    def __init__(self, model):
        self.total = self.correct = 0
        self.effective_step_histogram = torch.zeros(model.cfg.num_steps, dtype=torch.long)
        self.class_decision_counts = torch.zeros(model.cfg.num_classes, dtype=torch.long)
        self.first_spike_exact_tie_count = 0
        self.effective_step_sum = 0
        self.recurrent_current_abs_sum = self.recurrent_pre_rate_sum = 0.0
        self.decision_count = self.first_spike_tie_count = 0
        self.decision_step_sum = self.timed_decision_count = 0
        self.decision_step_histogram = torch.zeros(model.cfg.num_steps, dtype=torch.long)
        self.loss_sum = self.confidence_sum = self.entropy_sum = 0.0
        self.hidden_active = [0.0] * model.num_hidden
        self.hidden_mean = [0.0] * model.num_hidden
        self.raw_mean = [0.0] * model.num_hidden
        self.winners = [torch.zeros(width, dtype=torch.float64) for width in model.cfg.hidden_dims]
        self.input_rate_sum = self.output_rate_sum = self.output_silent_sum = 0.0
        self.output_spikes = torch.zeros(model.cfg.num_classes, dtype=torch.float64)

    @torch.no_grad()
    def add(self, details, targets):
        probs = details["probs"]
        batch = len(targets)
        self.total += batch
        self.recurrent_current_abs_sum += float(details["recurrent_mean_abs_current"].sum())
        self.recurrent_pre_rate_sum += float(details["recurrent_pre_rates"].mean()) * batch
        predictions = details.get("predictions")
        if predictions is None:
            predictions = probs.argmax(dim=1)  # 兼容旧 legacy details。
        decided = predictions >= 0
        self.correct += int((decided & (predictions == targets)).sum())
        self.decision_count += int(decided.sum())
        self.class_decision_counts += torch.bincount(predictions[decided].to(device="cpu"), minlength=len(self.class_decision_counts))
        effective = details["effective_steps"].to(device="cpu")
        self.effective_step_sum += int(effective.sum())
        self.effective_step_histogram += torch.bincount(effective - 1, minlength=len(self.effective_step_histogram))
        self.first_spike_exact_tie_count += int(details["first_spike_exact_ties"].sum())
        if "first_spike_ties" in details:
            self.first_spike_tie_count += int((decided & details["first_spike_ties"]).sum())
        if "decision_steps" in details:
            self.decision_step_sum += int((details["decision_steps"][decided] + 1).sum())
            self.timed_decision_count += int(decided.sum())
            self.decision_step_histogram += torch.bincount(
                details["decision_steps"][decided].to(device="cpu"),
                minlength=len(self.decision_step_histogram),
            )
        loss = F.cross_entropy(details["logits"], targets, reduction="sum")
        if not torch.isfinite(loss):
            raise FloatingPointError("交叉熵出现 NaN/Inf；请减小学习率或输入幅值")
        self.loss_sum += float(loss)
        self.confidence_sum += float(probs.max(dim=1).values.sum())
        self.entropy_sum += float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=1)).sum())
        self.input_rate_sum += float(details["input_rates"].mean()) * batch
        output_rates = details["output_rates"]
        self.output_rate_sum += float(output_rates.mean()) * batch
        self.output_silent_sum += float((output_rates.sum(dim=1) == 0).sum())
        self.output_spikes += output_rates.sum(dim=0).to(device="cpu", dtype=torch.float64)
        for index, (post, raw) in enumerate(zip(details["hidden"], details["raw_hidden"])):
            positive = post > 0
            self.hidden_active[index] += float(positive.float().mean()) * batch
            self.hidden_mean[index] += float(post.mean()) * batch
            self.raw_mean[index] += float(raw.mean()) * batch
            self.winners[index] += positive.sum(dim=0).to(device="cpu", dtype=torch.float64)

    def result(self):
        if not self.total:
            raise ValueError("数据加载器为空")
        rates = [counts / self.total for counts in self.winners]
        p95 = None
        if self.timed_decision_count:
            rank = math.ceil(0.95 * self.timed_decision_count)
            p95 = int(torch.searchsorted(self.decision_step_histogram.cumsum(0), rank)) + 1
        late_start = math.floor(0.75 * len(self.decision_step_histogram))
        return {
            "samples": self.total,
            "mean_abs_recurrent_current": self.recurrent_current_abs_sum / self.total,
            "recurrent_pre_mean_rate": self.recurrent_pre_rate_sum / self.total,
            "recurrent_feedback_delay_steps": 1,
            "recurrent_normalization": "per_sample_effective_steps_then_rewarded_samples",
            "activity_rate_denominator": "per_sample_effective_steps",
            "reward_timing": "fixed_window_end",
            "effective_step_histogram": self.effective_step_histogram.tolist(),
            "mean_effective_steps": self.effective_step_sum / self.total,
            "min_effective_steps": int(self.effective_step_histogram.nonzero()[0]) + 1,
            "max_effective_steps": int(self.effective_step_histogram.nonzero()[-1]) + 1,
            "class_decision_counts": self.class_decision_counts.tolist(),
            "first_spike_exact_tie_fraction": self.first_spike_exact_tie_count / self.total,
            "acc": 100.0 * self.correct / self.total,
            "decision_coverage": self.decision_count / self.total,
            "first_spike_tie_fraction": self.first_spike_tie_count / self.total,
            "mean_decision_step": self.decision_step_sum / self.timed_decision_count if self.timed_decision_count else None,
            "decision_step_histogram": self.decision_step_histogram.tolist(),
            "decision_step_p95": p95,
            "late_decision_fraction": int(self.decision_step_histogram[late_start:].sum()) / self.total,
            "loss": self.loss_sum / self.total,
            "confidence": self.confidence_sum / self.total,
            "entropy": self.entropy_sum / self.total,
            "hidden_rates": [v / self.total for v in self.hidden_active],
            "hidden_means": [v / self.total for v in self.hidden_mean],
            "raw_hidden_means": [v / self.total for v in self.raw_mean],
            # hidden_rates 是样本窗口内至少发放一次的神经元比例，不受 k/width 上限约束。
            # spike_rates 先按各样本有效步数归一，再对样本平均；不超过 k/width。
            "spike_rates": [v / self.total for v in self.hidden_mean],
            "candidate_rates": [v / self.total for v in self.raw_mean],
            "input_mean_rate": self.input_rate_sum / self.total,
            "output_mean_spike_rate": self.output_rate_sum / self.total,
            "output_silent_sample_fraction": self.output_silent_sum / self.total,
            "output_neuron_spike_rates": (self.output_spikes / self.total).tolist(),
            "neuron_winner_rates": [rate.tolist() for rate in rates],
            "unused_neuron_fractions": [float((rate == 0).double().mean()) for rate in rates],
        }


def resident_batches(loader):
    """Slice the existing MNIST image/label tensors with the original sampler and RNG.

    Construct the regular iterator so PyTorch makes its own base-seed draw.
    A shuffled epoch uses that iterator's live batch sampler, including its
    terminal RNG draw and its behavior when iteration stops partway through.
    """
    iterator = iter(loader)
    if (type(loader) is not DataLoader or loader.num_workers or loader.pin_memory
            or loader.collate_fn is not default_collate or type(loader.batch_sampler) is not BatchSampler):
        return iterator
    data = loader.dataset
    start = 0
    if type(data) is Subset:
        indices = data.indices
        if not isinstance(indices, range) or indices.step != 1 or indices.start < 0 or indices.stop > len(data.dataset):
            return iterator
        start, data = indices.start, data.dataset
    if type(data) is not TensorDataset or len(data.tensors) != 2:
        return iterator
    images, targets = data.tensors
    n, batch = len(loader.dataset), loader.batch_size
    if type(loader.sampler) is SequentialSampler:
        limit = n - n % batch if loader.drop_last else n
        return ((images[start+i:start+min(i+batch, n)], targets[start+i:start+min(i+batch, n)])
                for i in range(0, limit, batch))
    # PyTorch does not expose the already-initialized sampler iterator publicly.
    # Keep standard collation if that implementation detail changes.
    sampler = getattr(iterator, "_sampler_iter", None)
    if batch == 1 and type(loader.sampler) is RandomSampler and sampler is not None:
        def shuffled_singletons():
            for indices in sampler:
                i = start + indices[0]
                yield images[i:i+1], targets[i:i+1]
        return shuffled_singletons()
    return iterator


@torch.jit.script
def _run_online_epoch_b1_script(
    all_drives: torch.Tensor,
    all_targets: torch.Tensor,
    sample_order: torch.Tensor,
    hidden_weight: torch.Tensor,
    output_weight: torch.Tensor,
    recurrent_weight: torch.Tensor,
    rec_l1_budget: torch.Tensor,
    hidden_lr_mult: torch.Tensor,
    recurrent_lr_mult: torch.Tensor,
    output_lr_mult: torch.Tensor,
    recurrent_divisor: float,
    hidden_decay: float,
    output_decay: float,
    hidden_threshold: float,
    output_threshold: float,
    hidden_divisor: float,
    output_divisor: float,
    k: int,
    steps: int,
    reset_suppressed: bool,
    pre_decay: float,
    eligibility_decay: float,
    recurrent_forward_enabled: bool,
    hidden_refractory_steps: int,
    hidden_adapt_jump: float,
    hidden_adapt_decay: float,
    out_syn_beta: float,
    out_lateral_inh: float,
    rec_apical_gain: float,
    rec_lateral_inh: float,
    rpe_rival_tau: float,
    rpe_min_floor: float,
    rec_ne_boost: float,
    out_rival_ltd: float,
    in_err_ach: float,
    out_d2_surround: float,
    rec_apical_sat: float,
    rec_surprise_boost: float,
    rec_homeo_floor: float,
    out_urgency_hold: float,
    ff_std_drop: float,
    ff_std_floor: float,
    out_conflict_margin: float,
    rec_err_apical: float,
    rec_err_recruit: float,
    rec_signed_limit: float,
    rec_oja_idle_gamma: float,
    recurrent_allow_self: bool,
    base_lr_in: float,
    base_lr_out: float,
    base_lr_rec: float,
    beta_in: float,
    beta_out: float,
    beta_rec: float,
    coeff: float,
    global_reward_pos: float,
    global_reward_neg: float,
    correct_class_boost_on_error: float,
    rstdp_w_min: float,
    rstdp_w_max: float,
    readout_temperature: float,
) -> Dict[str, torch.Tensor]:
    n_samples = sample_order.shape[0]
    in_dim = all_drives.shape[1]
    hidden_width = hidden_weight.shape[0]
    output_width = output_weight.shape[0]
    dtype = hidden_weight.dtype
    dev = hidden_weight.device

    # Reusable L1-cache-resident scratch buffers across all 3000 samples
    phase = torch.zeros((1, in_dim), dtype=dtype, device=dev)
    input_sum = torch.zeros((1, in_dim), dtype=dtype, device=dev)
    hidden_membrane = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    can_fire_at = torch.zeros((1, hidden_width), dtype=torch.long, device=dev)
    adapt_thresh = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    output_membrane = torch.zeros((1, output_width), dtype=dtype, device=dev)
    out_syn_current = torch.zeros((1, output_width), dtype=dtype, device=dev)
    previous_hidden_spikes = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    recurrent_pre_sum = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    hidden_count = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    output_count = torch.zeros((1, output_width), dtype=dtype, device=dev)
    candidate_count = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    pre_trace = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    eligibility_at_decision = torch.zeros((1, hidden_width), dtype=dtype, device=dev)
    hidden_spikes = torch.zeros((steps, 1, hidden_width), dtype=dtype, device=dev)
    recurrent_pre_spikes = torch.zeros((steps, 1, hidden_width), dtype=dtype, device=dev)
    ff_vesicle = torch.ones((1, in_dim), dtype=dtype, device=dev)
    first_steps = torch.full((1, output_width), steps, dtype=torch.long, device=dev)
    decision_voltages = torch.zeros((1, output_width), dtype=dtype, device=dev)
    modulation = torch.zeros((1, output_width), dtype=dtype, device=dev)
    winners_mask_buf = torch.zeros((1, hidden_width), dtype=torch.bool, device=dev)
    err_vec = torch.zeros((output_width,), dtype=dtype, device=dev)
    recruit_vec = torch.zeros((hidden_width,), dtype=dtype, device=dev)

    # Incrementally maintained recurrent row-L1 cache (avoids 3000x 500x500 full scans)
    rec_row_l1 = recurrent_weight.abs().sum(dim=1) if rec_homeo_floor > 0.0 else torch.zeros((0,), dtype=dtype, device=dev)
    floor_target = rec_l1_budget * rec_homeo_floor if rec_homeo_floor > 0.0 else torch.zeros((0,), dtype=dtype, device=dev)

    track_rival = (rpe_rival_tau > 0.0) or (out_rival_ltd > 0.0) or (out_d2_surround > 0.0) or (rec_surprise_boost > 0.0)
    track_rival1 = (out_rival_ltd > 0.0) or (out_d2_surround > 0.0)

    # EpochMeter accumulators
    correct_cnt = 0
    decision_cnt = 0
    tie_cnt = 0
    exact_tie_cnt = 0
    eff_step_sum = 0
    dec_step_sum = 0
    eff_step_hist = torch.zeros((steps,), dtype=torch.long, device=dev)
    dec_step_hist = torch.zeros((steps,), dtype=torch.long, device=dev)
    cls_dec_counts = torch.zeros((output_width,), dtype=torch.long, device=dev)
    rec_curr_abs_acc = 0.0
    rec_pre_rate_acc = 0.0
    loss_acc = 0.0
    conf_acc = 0.0
    ent_acc = 0.0
    in_rate_acc = 0.0
    out_rate_acc = 0.0
    out_silent_acc = 0.0
    hid_active_acc = 0.0
    hid_mean_acc = 0.0
    raw_mean_acc = 0.0
    out_spikes_acc = torch.zeros((output_width,), dtype=torch.float64, device=dev)
    winners_acc = torch.zeros((hidden_width,), dtype=torch.float64, device=dev)

    out_upd_calls = 0
    out_upd_rows = 0
    out_target_corr = 0

    for s_i in range(n_samples):
        idx = int(sample_order[s_i].item())
        drive = all_drives[idx : idx + 1]
        target_1d = all_targets[idx : idx + 1]
        target_int = int(target_1d[0].item())

        phase.zero_()
        input_sum.zero_()
        hidden_membrane.zero_()
        if hidden_refractory_steps > 0:
            can_fire_at.zero_()
        if hidden_adapt_jump > 0.0:
            adapt_thresh.zero_()
        output_membrane.zero_()
        if out_syn_beta > 0.0:
            out_syn_current.zero_()
        previous_hidden_spikes.zero_()
        recurrent_pre_sum.zero_()
        hidden_count.zero_()
        output_count.zero_()
        candidate_count.zero_()
        pre_trace.zero_()
        eligibility_at_decision.zero_()
        first_steps.fill_(steps)
        if ff_std_drop > 0.0:
            ff_vesicle.fill_(1.0)

        pre_seen_flag = False
        urgency_val = 1.0
        conflict_val = 1.0
        eff_steps_int = 0
        pred_int = -1
        dec_step_int = steps
        tie_flag = False
        exact_tie_flag = False
        rival_gap_val = 0.0
        rival_idx_val = 0
        rival_v_val = 0.0
        sample_rec_abs = 0.0
        simulated_steps = 0

        for time_index in range(steps):
            eff_steps_int += 1
            adv_phase = phase + drive
            in_spikes = (adv_phase >= 1.0).to(dtype)
            phase = adv_phase - in_spikes
            if ff_std_drop > 0.0:
                ff_drive_spikes = in_spikes * ff_vesicle
                ff_vesicle = ff_vesicle - ff_std_drop * (ff_vesicle - ff_std_floor) * in_spikes
            else:
                ff_drive_spikes = in_spikes
            input_sum.add_(ff_drive_spikes)

            recurrent_pre = previous_hidden_spikes
            recurrent_pre_sum.add_(recurrent_pre)
            recurrent_pre_spikes[time_index].copy_(recurrent_pre)

            has_rec_pre = (time_index > 0) and bool((recurrent_pre != 0.0).any())
            current = F.linear(ff_drive_spikes, hidden_weight) / hidden_divisor
            if recurrent_forward_enabled and has_rec_pre:
                rec_curr = F.linear(recurrent_pre, recurrent_weight) / recurrent_divisor
                if rec_lateral_inh > 0.0:
                    rec_curr = rec_curr - rec_lateral_inh * rec_curr.clamp_min(0.0).mean(dim=1, keepdim=True)
                if rec_apical_gain > 0.0:
                    basal_depol = (hidden_membrane * hidden_decay + current).clamp_min(0.0)
                    if rec_apical_sat > 0.0:
                        basal_depol = torch.tanh(basal_depol / rec_apical_sat) * rec_apical_sat
                    rec_curr = rec_curr * (1.0 + rec_apical_gain * basal_depol)
                sample_rec_abs += float(rec_curr.abs().sum().item())
                current = current + rec_curr

            voltage = hidden_membrane * hidden_decay + current
            if hidden_refractory_steps > 0:
                voltage = voltage.masked_fill(can_fire_at > time_index, 0.0)
            if hidden_adapt_jump > 0.0:
                eff_thr = hidden_threshold + adapt_thresh
                eligible = voltage >= eff_thr
                candidate_count.add_(eligible.to(dtype))
                if k < hidden_width:
                    top_idx = torch.topk(voltage - adapt_thresh, k, dim=1, sorted=False).indices
                    winners_mask_buf.zero_()
                    winners_mask_buf.scatter_(1, top_idx, True)
                    emitted = eligible & winners_mask_buf
                else:
                    emitted = eligible
                if hidden_refractory_steps > 0:
                    can_fire_at.masked_fill_(emitted, time_index + hidden_refractory_steps + 1)
                h_spikes = emitted.to(dtype)
                next_v = voltage - eff_thr * h_spikes
                adapt_thresh = adapt_thresh * hidden_adapt_decay + hidden_adapt_jump * h_spikes
            else:
                eligible = voltage >= hidden_threshold
                candidate_count.add_(eligible.to(dtype))
                if k < hidden_width:
                    top_idx = torch.topk(voltage, k, dim=1, sorted=False).indices
                    winners_mask_buf.zero_()
                    winners_mask_buf.scatter_(1, top_idx, True)
                    emitted = eligible & winners_mask_buf
                else:
                    emitted = eligible
                if hidden_refractory_steps > 0:
                    can_fire_at.masked_fill_(emitted, time_index + hidden_refractory_steps + 1)
                h_spikes = emitted.to(dtype)
                next_v = voltage - hidden_threshold * h_spikes
            if reset_suppressed:
                next_v = next_v.masked_fill(eligible & (~emitted), 0.0)
            hidden_membrane = next_v
            hidden_count.add_(h_spikes)
            hidden_spikes[time_index].copy_(h_spikes)

            pre_trace = pre_trace * pre_decay + h_spikes
            if out_urgency_hold > 0.0 and pre_seen_flag:
                urgency_val = urgency_val * 0.5
            if out_conflict_margin > 0.0 and pre_seen_flag:
                conflict_val = conflict_val * 0.5
            if (not pre_seen_flag) and bool((h_spikes != 0.0).any()):
                pre_seen_flag = True

            out_curr = F.linear(h_spikes, output_weight) / output_divisor
            if out_lateral_inh > 0.0:
                out_curr = out_curr - out_lateral_inh * out_curr.clamp_min(0.0).mean(dim=1, keepdim=True)
            if out_syn_beta > 0.0:
                out_syn_current = out_syn_current * out_syn_beta + (1.0 - out_syn_beta) * out_curr
                out_curr = out_syn_current
            out_v = output_membrane * output_decay + out_curr
            if out_urgency_hold > 0.0:
                eff_out_thr = output_threshold * (1.0 + out_urgency_hold * urgency_val)
            else:
                eff_out_thr = output_threshold
            emitted_out = out_v >= eff_out_thr
            if out_conflict_margin > 0.0 and time_index < steps - 1 and output_width >= 2:
                top2_c = torch.topk(out_v, 2, dim=1, sorted=True).values
                if float((top2_c[0, 0] - top2_c[0, 1]).item()) < output_threshold * out_conflict_margin * conflict_val:
                    emitted_out = torch.zeros_like(emitted_out)
            out_event = emitted_out.to(dtype)
            output_membrane = out_v - eff_out_thr * out_event
            output_count.add_(out_event)
            first_steps = torch.where(emitted_out & (first_steps == steps), time_index, first_steps)

            simulated_steps = time_index + 1
            if bool(emitted_out.any()):
                cand_v = out_v.masked_fill(~emitted_out, float("-inf"))
                pred_int = int(cand_v.argmax(dim=1)[0].item())
                dec_step_int = time_index
                emit_sum = int(emitted_out.sum().item())
                tie_flag = emit_sum > 1
                top_val = cand_v.max()
                exact_tie_flag = int(((cand_v == top_val) & emitted_out).sum().item()) > 1
                if track_rival and output_width >= 2:
                    top2 = torch.topk(out_v, 2, dim=1, sorted=True)
                    t2v = top2.values
                    rival_gap_val = float((t2v[0, 0] - t2v[0, 1]).clamp_min(0.0).item())
                    if track_rival1:
                        t2i = top2.indices
                        i0 = int(t2i[0, 0].item())
                        if i0 == pred_int:
                            rival_idx_val = int(t2i[0, 1].item())
                            rival_v_val = float(t2v[0, 1].item())
                        else:
                            rival_idx_val = i0
                            rival_v_val = float(t2v[0, 0].item())
                    if out_d2_surround > 0.0:
                        decision_voltages.copy_(out_v)
                eligibility_at_decision.copy_(pre_trace)
                break
            else:
                previous_hidden_spikes = h_spikes

        denom_f = float(eff_steps_int)
        input_rate = input_sum / denom_f
        hidden_rate = hidden_count / denom_f
        output_rate = output_count / denom_f
        raw_hidden_rate = candidate_count / denom_f
        rec_pre_rate = recurrent_pre_sum / denom_f

        # Online EpochMeter stats (pre-update prediction)
        eff_step_sum += eff_steps_int
        eff_step_hist[eff_steps_int - 1] += 1
        rec_curr_abs_acc += sample_rec_abs / (denom_f * float(hidden_width))
        rec_pre_rate_acc += float(rec_pre_rate.mean().item())
        if pred_int >= 0:
            decision_cnt += 1
            if pred_int == target_int:
                correct_cnt += 1
            cls_dec_counts[pred_int] += 1
            dec_step_sum += dec_step_int + 1
            dec_step_hist[dec_step_int] += 1
            if tie_flag:
                tie_cnt += 1
            if exact_tie_flag:
                exact_tie_cnt += 1

        scores = (steps - first_steps).to(dtype)
        if pred_int >= 0:
            scores[0, pred_int] = scores[0, pred_int] + 0.25
        logits = scores / readout_temperature
        probs = torch.softmax(logits, dim=1)
        loss_acc += float(F.cross_entropy(logits, target_1d, reduction="sum").item())
        conf_acc += float(probs.max().item())
        ent_acc += float((-(probs * probs.clamp_min(1e-12).log()).sum()).item())
        in_rate_acc += float(input_rate.mean().item())
        out_rate_acc += float(output_rate.mean().item())
        if float(output_rate.sum().item()) == 0.0:
            out_silent_acc += 1.0
        out_spikes_acc.add_(output_rate[0].to(torch.float64))
        pos_hid = hidden_rate > 0.0
        hid_active_acc += float(pos_hid.to(dtype).mean().item())
        hid_mean_acc += float(hidden_rate.mean().item())
        raw_mean_acc += float(raw_hidden_rate.mean().item())
        winners_acc.add_(pos_hid[0].to(torch.float64))

        # === Plasticity 1: Feedforward W_in sparse Oja ===
        is_correct = (pred_int >= 0) and (pred_int == target_int)
        lr_in_step = base_lr_in
        lr_out_step = base_lr_out
        if rpe_rival_tau > 0.0 and is_correct:
            rpe_scale = max(rpe_min_floor, math.exp(-rival_gap_val / rpe_rival_tau))
            lr_in_step = lr_in_step * rpe_scale
            lr_out_step = lr_out_step * rpe_scale

        if in_err_ach > 0.0:
            h_mod_val = global_reward_pos if is_correct else (in_err_ach * global_reward_pos)
        else:
            h_mod_val = global_reward_pos if is_correct else 0.0

        if lr_in_step > 0.0 and h_mod_val != 0.0:
            rows_in = torch.nonzero(hidden_rate[0])[:, 0]
            if rows_in.numel() > 0:
                old_in = hidden_weight.index_select(0, rows_in)
                y_in = hidden_rate.index_select(1, rows_in)
                hebb_in = coeff * ((h_mod_val * y_in).t() @ input_rate)
                damp_in = coeff * beta_in * (abs(h_mod_val) * y_in.square()).mean(dim=0).unsqueeze(1) * old_in
                cand_in = old_in + (hebb_in - damp_in) * (lr_in_step * hidden_lr_mult.index_select(0, rows_in))
                hidden_weight.index_copy_(0, rows_in, cand_in)

        # === Plasticity 2: Readout W_out first-spike R-STDP ===
        if lr_out_step > 0.0:
            tail_steps = max(0, steps - 1 - dec_step_int)
            tail_t = torch.full((1,), float(tail_steps), dtype=dtype, device=dev)
            tail_factor = torch.pow(eligibility_decay, tail_t)
            eligibility = eligibility_at_decision * tail_factor.unsqueeze(1)
            valid_pred = (pred_int >= 0) and (pred_int < output_width)
            has_elig = float(eligibility.sum().item()) > 0.0
            modulation.zero_()
            did_t_corr = 0
            if valid_pred and has_elig:
                modulation[0, pred_int] = global_reward_pos if is_correct else (-global_reward_neg)
                if (not is_correct) and correct_class_boost_on_error > 0.0:
                    modulation[0, target_int] = modulation[0, target_int] + correct_class_boost_on_error
                    did_t_corr = 1
                if is_correct and (out_rival_ltd > 0.0 or out_d2_surround > 0.0):
                    tau_d2 = rpe_rival_tau if rpe_rival_tau > 0.0 else 0.68
                    surp_d2 = math.exp(-rival_gap_val / tau_d2)
                    rpe_div = max(max(1e-4, rpe_min_floor), surp_d2) if rpe_rival_tau > 0.0 else 1.0
                    if out_rival_ltd > 0.0 and rival_v_val > 0.0 and rival_idx_val != pred_int:
                        v_ratio = min(1.0, max(0.0, rival_v_val / output_threshold))
                        modulation[0, rival_idx_val] = modulation[0, rival_idx_val] - out_rival_ltd * (surp_d2 / rpe_div) * v_ratio
                    if out_d2_surround > 0.0:
                        sc_surr = out_d2_surround * (surp_d2 / rpe_div)
                        for cls_i in range(output_width):
                            if cls_i == pred_int or (out_rival_ltd > 0.0 and cls_i == rival_idx_val):
                                continue
                            vc = float(decision_voltages[0, cls_i].item())
                            if vc > 0.0:
                                vr = min(1.0, vc / output_threshold)
                                modulation[0, cls_i] = modulation[0, cls_i] - sc_surr * (vr * vr)
            act_out_mask = modulation[0] != 0.0
            if bool(act_out_mask.any()):
                row_w_out = output_weight[act_out_mask]
                sel_mod = modulation[:, act_out_mask]
                raw_d_out = coeff * (sel_mod.t() @ eligibility)
                soft_d_out = torch.where(
                    raw_d_out >= 0.0,
                    raw_d_out * (rstdp_w_max - row_w_out),
                    raw_d_out * (row_w_out - rstdp_w_min),
                )
                post_r_sel = output_rate[:, act_out_mask]
                damp_out = coeff * beta_out * (sel_mod.abs() * post_r_sel.square()).mean(dim=0).unsqueeze(1) * row_w_out
                bounded_out = (row_w_out + (soft_d_out - damp_out) * (lr_out_step * output_lr_mult)).clamp(rstdp_w_min, rstdp_w_max)
                output_weight[act_out_mask] = bounded_out
                out_upd_calls += 1
                out_upd_rows += int(act_out_mask.sum().item())
                out_target_corr += did_t_corr

        # === Plasticity 3: Recurrent W_rec causal-step Oja or Apical Error ===
        if base_lr_rec > 0.0 and global_reward_pos > 0.0:
            if not is_correct:
                if rec_err_apical > 0.0 and simulated_steps >= 2:
                    pre_seq = recurrent_pre_spikes[:simulated_steps, 0]
                    post_seq = hidden_spikes[:simulated_steps, 0]
                    act_t = pre_seq.ne(0.0).any(dim=1)
                    if bool(act_t.any()):
                        err_vec.zero_()
                        err_vec[target_int] = 1.0
                        if 0 <= pred_int < output_width and pred_int != target_int:
                            err_vec[pred_int] = -1.0
                        apical = output_weight.t() @ err_vec
                        amax = float(apical.abs().max().item())
                        if amax > 1e-8:
                            apical_n = apical / amax
                            pre_act = pre_seq[act_t]
                            post_act = post_seq[act_t]
                            recruit_vec.zero_()
                            if rec_err_recruit > 0.0:
                                basal_drive = (hidden_weight @ input_rate[0]).clamp_min(0.0)
                                bmax = float(basal_drive.max().item())
                                if bmax > 1e-8:
                                    basal_gate = 0.15 + 0.85 * (basal_drive / bmax)
                                else:
                                    basal_gate = torch.ones_like(apical_n)
                                top_v_r, top_i_r = torch.topk(apical_n.clamp_min(0.0) * basal_gate, k)
                                recruit_vec.scatter_(0, top_i_r, top_v_r)
                            teach = post_act * apical_n.unsqueeze(0) + rec_err_recruit * recruit_vec.unsqueeze(0) * (1.0 - post_act)
                            rows_e = torch.nonzero(teach.ne(0.0).any(dim=0))[:, 0]
                            if rows_e.numel() > 0:
                                eff_len = max(1.0, denom_f)
                                step_w = (1.0 / eff_len) * global_reward_pos
                                teach_sel = teach.index_select(1, rows_e)
                                hebb_err = coeff * ((teach_sel * step_w).t() @ pre_act)
                                cur_w_e = recurrent_weight.index_select(0, rows_e)
                                damp_r_e = (teach_sel.square() * step_w).sum(dim=0)
                                damp_err = coeff * beta_rec * damp_r_e.unsqueeze(1) * cur_w_e
                                eff_lr_e = base_lr_rec * rec_err_apical
                                if rec_ne_boost > 0.0:
                                    eff_lr_e = eff_lr_e * (1.0 + rec_ne_boost)
                                rf_e = recurrent_lr_mult.index_select(0, rows_e)
                                cand_e = (cur_w_e + (eff_lr_e * rf_e) * (hebb_err - damp_err)).clamp(-rec_signed_limit, rstdp_w_max)
                                if not recurrent_allow_self:
                                    cand_e[torch.arange(rows_e.numel(), device=dev), rows_e] = 0.0
                                recurrent_weight.index_copy_(0, rows_e, cand_e)
                                if rec_homeo_floor > 0.0:
                                    rec_row_l1.index_copy_(0, rows_e, cand_e.abs().sum(dim=1))
                                    need_b_e = rec_row_l1 < floor_target
                                    if bool(need_b_e.any()):
                                        b_rows_e = torch.nonzero(need_b_e)[:, 0]
                                        lr_rat_e = (floor_target.index_select(0, b_rows_e).clamp_min(1e-12).log() - (rec_row_l1.index_select(0, b_rows_e) + 1e-12).log()).clamp(0.0, 2.0)
                                        sc_e = (0.025 * lr_rat_e).exp().unsqueeze(1)
                                        boosted_e = recurrent_weight.index_select(0, b_rows_e) * sc_e
                                        if not recurrent_allow_self:
                                            boosted_e[torch.arange(b_rows_e.numel(), device=dev), b_rows_e] = 0.0
                                        recurrent_weight.index_copy_(0, b_rows_e, boosted_e)
                                        rec_row_l1.index_copy_(0, b_rows_e, boosted_e.abs().sum(dim=1))
            else:
                pre_c = recurrent_pre_spikes[:simulated_steps]
                post_c = hidden_spikes[:simulated_steps]
                has_any_rec_pre = bool(pre_c.ne(0.0).any())
                lr_rec_step = base_lr_rec
                if rec_ne_boost > 0.0 and has_any_rec_pre:
                    lr_rec_step = lr_rec_step * (1.0 + rec_ne_boost)
                if rec_surprise_boost > 0.0 and has_any_rec_pre:
                    tau_s = rpe_rival_tau if rpe_rival_tau > 0.0 else 0.68
                    lr_rec_step = lr_rec_step * (1.0 + rec_surprise_boost * math.exp(-rival_gap_val / tau_s))
                w_sample = (1.0 / denom_f) * global_reward_pos
                rows_r = torch.nonzero(post_c[:, 0, :].ne(0.0).any(dim=0))[:, 0]
                if rows_r.numel() > 0:
                    post_sel = post_c.index_select(2, rows_r)
                    cur_w_r = recurrent_weight.index_select(0, rows_r)
                    rf_r = recurrent_lr_mult.index_select(0, rows_r)
                    flat_post = (post_sel * w_sample).reshape(-1, rows_r.numel())
                    flat_pre = pre_c.reshape(-1, hidden_width)
                    hebb_r = coeff * (flat_post.t() @ flat_pre)
                    if rec_oja_idle_gamma != 1.0:
                        has_pre_t = pre_c.ne(0.0).any(dim=2, keepdim=True).to(dtype)
                        step_sc = has_pre_t + rec_oja_idle_gamma * (1.0 - has_pre_t)
                        damp_rate_r = (post_sel.square() * step_sc * w_sample).sum(dim=[0, 1])
                    else:
                        damp_rate_r = (post_sel.square() * w_sample).sum(dim=[0, 1])
                    damp_r = coeff * beta_rec * damp_rate_r.unsqueeze(1) * cur_w_r
                    cand_r = cur_w_r + (lr_rec_step * rf_r) * (hebb_r - damp_r)
                    if rec_err_apical > 0.0 or rec_signed_limit > 0.0:
                        cand_r = cand_r.clamp(-rec_signed_limit, rstdp_w_max)
                    if not recurrent_allow_self:
                        cand_r[torch.arange(rows_r.numel(), device=dev), rows_r] = 0.0
                    recurrent_weight.index_copy_(0, rows_r, cand_r)
                    if rec_homeo_floor > 0.0:
                        rec_row_l1.index_copy_(0, rows_r, cand_r.abs().sum(dim=1))
                        need_b_r = rec_row_l1 < floor_target
                        if bool(need_b_r.any()):
                            b_rows_r = torch.nonzero(need_b_r)[:, 0]
                            lr_rat_r = (floor_target.index_select(0, b_rows_r).clamp_min(1e-12).log() - (rec_row_l1.index_select(0, b_rows_r) + 1e-12).log()).clamp(0.0, 2.0)
                            sc_r = (0.025 * lr_rat_r).exp().unsqueeze(1)
                            boosted_r = recurrent_weight.index_select(0, b_rows_r) * sc_r
                            if not recurrent_allow_self:
                                boosted_r[torch.arange(b_rows_r.numel(), device=dev), b_rows_r] = 0.0
                            recurrent_weight.index_copy_(0, b_rows_r, boosted_r)
                            rec_row_l1.index_copy_(0, b_rows_r, boosted_r.abs().sum(dim=1))

    int_stats = torch.tensor(
        [n_samples, correct_cnt, decision_cnt, tie_cnt, exact_tie_cnt, eff_step_sum, dec_step_sum, out_upd_calls, out_upd_rows, out_target_corr],
        dtype=torch.long,
        device=dev,
    )
    float_stats = torch.tensor(
        [rec_curr_abs_acc, rec_pre_rate_acc, loss_acc, conf_acc, ent_acc, in_rate_acc, out_rate_acc, out_silent_acc, hid_active_acc, hid_mean_acc, raw_mean_acc],
        dtype=torch.float64,
        device=dev,
    )
    return {
        "int_stats": int_stats,
        "float_stats": float_stats,
        "eff_step_hist": eff_step_hist,
        "dec_step_hist": dec_step_hist,
        "cls_dec_counts": cls_dec_counts,
        "out_spikes_acc": out_spikes_acc,
        "winners_acc": winners_acc,
    }


def _can_use_fast_b1_epoch(model, loader, device, training):
    if not training:
        return False
    cfg = model.cfg
    if (
        str(device) != "cpu"
        or cfg.batch_size != 1
        or cfg.forward_backend != "script"
        or cfg.input_encoding != "rate"
        or cfg.output_noise_std != 0.0
        or cfg.port_split_frac != 0.0
        or cfg.post_onset_hops != 0
        or cfg.in_winner_spec != 0.0
        or cfg.out_spike_target != 1
        or cfg.max_recurrent_hops != 0
        or cfg.monitor_hebb_balance
        or model.num_hidden != 1
        or list(model.norm_modes) != ["oja", "oja"]
        or not hasattr(model, "hidden_base_b")
        or getattr(model, "_uniform_profile", False)
        or getattr(model, "_manual_hidden_zeros", False)
    ):
        return False
    if (
        type(loader) is not DataLoader
        or loader.num_workers
        or type(loader.dataset) is not TensorDataset
        or len(loader.dataset.tensors) != 2
        or type(loader.sampler) is not RandomSampler
    ):
        return False
    return True


@torch.no_grad()
def run_epoch(model, loader, device, training=False, epoch_index=0, progress_callback=None):
    model.train(training)
    if _can_use_fast_b1_epoch(model, loader, device, training):
        if getattr(model, "_frozen_lock", False):
            raise AssertionError("Frozen evaluation attempted learning")
        iterator = iter(loader)
        sampler = getattr(iterator, "_sampler_iter", None)
        if sampler is not None:
            order_list = [indices[0] for indices in sampler]
            sample_order = torch.tensor(order_list, dtype=torch.long)
            cfg = model.cfg
            cached_drives = getattr(loader, "_cached_all_drives", None)
            images_t, targets_t = loader.dataset.tensors
            w_dtype = model.layers[0].weight.dtype
            if cached_drives is None or cached_drives[0] != cfg.input_scale or cached_drives[1] != w_dtype:
                drives = (images_t.reshape(images_t.shape[0], cfg.input_dim).to(dtype=w_dtype) * cfg.input_scale).clamp(0.0, 1.0).contiguous()
                loader._cached_all_drives = (cfg.input_scale, w_dtype, drives)
            else:
                drives = cached_drives[2]
            k_cur = kwta_count(cfg.hidden_dims[0], model.current_k_wta_sparsities[0], cfg.kwta_count_mode)
            rec_div = math.sqrt(cfg.hidden_dims[0]) if cfg.recurrent_scale_by_sqrt_fan_in else 1.0
            if cfg.rec_sqrt_k_scale > 0.0 and cfg.recurrent_scale_by_sqrt_fan_in:
                rec_div = rec_div * ((float(k_cur) / float(cfg.hidden_dims[0])) ** (0.5 * cfg.rec_sqrt_k_scale))
            lrs_ep = model.learning_rates(epoch_index)
            lr_rec_ep = model.recurrent_learning_rate(epoch_index)
            res = _run_online_epoch_b1_script(
                drives,
                targets_t,
                sample_order,
                model.layers[0].weight,
                model.layers[1].weight,
                model.recurrent_layer.weight,
                model.recurrent_layer.l1_budget,
                model.hidden_lr_multipliers,
                model.recurrent_lr_multipliers,
                model.output_lr_multipliers,
                float(rec_div),
                float(cfg.lif_decays[0]),
                float(cfg.lif_decays[1]),
                float(cfg.lif_thresholds[0]),
                float(cfg.lif_thresholds[1]),
                math.sqrt(cfg.input_dim) if cfg.scale_linear_by_sqrt_fan_in else 1.0,
                math.sqrt(cfg.hidden_dims[0]) if cfg.scale_linear_by_sqrt_fan_in else 1.0,
                int(k_cur),
                int(cfg.num_steps),
                bool(cfg.kwta_reset_suppressed),
                math.exp(-cfg.time_step_ms / cfg.rstdp_tau_pre_ms),
                math.exp(-cfg.time_step_ms / cfg.rstdp_tau_elig_ms),
                bool(cfg.recurrent_forward_enabled),
                int(cfg.hidden_refractory_steps),
                float(cfg.hidden_adapt_jump),
                float(cfg.hidden_adapt_decay),
                float(cfg.out_syn_beta),
                float(cfg.out_lateral_inh),
                float(cfg.rec_apical_gain),
                float(cfg.rec_lateral_inh),
                float(cfg.rpe_rival_tau),
                float(cfg.rpe_min_floor),
                float(cfg.rec_ne_boost),
                float(cfg.out_rival_ltd),
                float(cfg.in_err_ach),
                float(cfg.out_d2_surround),
                float(cfg.rec_apical_sat),
                float(cfg.rec_surprise_boost),
                float(cfg.rec_homeo_floor),
                float(cfg.out_urgency_hold),
                float(cfg.ff_std_drop),
                float(cfg.ff_std_floor),
                float(cfg.out_conflict_margin),
                float(cfg.rec_err_apical),
                float(cfg.rec_err_recruit),
                float(cfg.rec_signed_limit),
                float(cfg.rec_oja_idle_gamma),
                bool(cfg.recurrent_allow_self_connections),
                float(lrs_ep[0]),
                float(lrs_ep[1]),
                float(lr_rec_ep),
                float(cfg.oja_betas[0]),
                float(cfg.oja_betas[1]),
                float(cfg.recurrent_oja_beta),
                float(cfg.hebb_a_plus - cfg.hebb_a_minus),
                float(cfg.global_reward_pos),
                float(cfg.global_reward_neg),
                float(cfg.correct_class_boost_on_error),
                float(cfg.rstdp_weight_min),
                float(cfg.rstdp_weight_max),
                float(cfg.readout_temperature),
            )
            for w_t in (model.layers[0].weight, model.layers[1].weight, model.recurrent_layer.weight):
                if not torch.isfinite(w_t).all():
                    raise FloatingPointError("Fast online epoch produced NaN/Inf weights")
            ist = res["int_stats"].tolist()
            fst = res["float_stats"].tolist()
            if not math.isfinite(fst[2]):
                raise FloatingPointError("交叉熵出现 NaN/Inf；请减小学习率或输入幅值")
            meter = EpochMeter(model)
            meter.total = int(ist[0])
            meter.correct = int(ist[1])
            meter.decision_count = int(ist[2])
            meter.timed_decision_count = int(ist[2])
            meter.first_spike_tie_count = int(ist[3])
            meter.first_spike_exact_tie_count = int(ist[4])
            meter.effective_step_sum = int(ist[5])
            meter.decision_step_sum = int(ist[6])
            meter.effective_step_histogram = res["eff_step_hist"].cpu()
            meter.decision_step_histogram = res["dec_step_hist"].cpu()
            meter.class_decision_counts = res["cls_dec_counts"].cpu()
            meter.recurrent_current_abs_sum = float(fst[0])
            meter.recurrent_pre_rate_sum = float(fst[1])
            meter.loss_sum = float(fst[2])
            meter.confidence_sum = float(fst[3])
            meter.entropy_sum = float(fst[4])
            meter.input_rate_sum = float(fst[5])
            meter.output_rate_sum = float(fst[6])
            meter.output_silent_sum = float(fst[7])
            meter.hidden_active[0] = float(fst[8])
            meter.hidden_mean[0] = float(fst[9])
            meter.raw_mean[0] = float(fst[10])
            meter.output_spikes = res["out_spikes_acc"].cpu()
            meter.winners[0] = res["winners_acc"].cpu()
            counts = getattr(model, "output_update_counters", None)
            if counts is None:
                counts = model.output_update_counters = {
                    "successful_output_update_calls": 0,
                    "active_row_update_events": 0,
                    "target_correction_samples": 0,
                }
            counts["successful_output_update_calls"] += int(ist[7])
            counts["active_row_update_events"] += int(ist[8])
            counts["target_correction_samples"] += int(ist[9])
            if progress_callback is not None:
                progress_callback(meter.total, meter.total, meter)
            return meter.result()

    meter = EpochMeter(model)
    for step, (images, targets) in enumerate(resident_batches(loader), start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        details = model(images, return_details=True)
        # 训练指标是训练过程中逐 batch 的更新前预测，不是 epoch 末重评估。
        meter.add(details, targets)
        if training:
            model.feedforward_update(details, targets, epoch_index)
        if progress_callback is not None:
            progress_callback(step, len(loader), meter)
    return meter.result()


def tensor_state_hash(model):
    """Hash numeric initialization independently of runtime/config extra state."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if torch.is_tensor(value):
            value = value.detach().cpu().contiguous()
            digest.update(name.encode())
            digest.update(str(value.dtype).encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def _training_lock(path):
    """Nonblocking process lock, released even when training raises an error."""
    with Path(path).open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b'\0')
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('该输出目录已有训练进程，请勿重复运行。') from exc
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('该输出目录已有训练进程，请勿重复运行。') from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


def save_pt(path, value):
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    os.replace(tmp, path)


def rng_state(loader=None, eval_loader=None):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
        torch=torch.get_rng_state().clone(),
        loader=loader.generator.get_state().clone() if loader is not None else None,
        eval_loader=eval_loader.generator.get_state().clone() if eval_loader is not None else None,
        cuda=[value.cpu().clone() for value in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [])


def restore_rng(state, loader=None, eval_loader=None):
    assert set(state) == {'python', 'numpy', 'torch', 'loader', 'eval_loader', 'cuda'}, 'CPU5 resume requires complete RNG families'
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if loader is not None:
        assert state['loader'] is not None
        loader.generator.set_state(state['loader'].cpu())
    if eval_loader is not None:
        assert state['eval_loader'] is not None
        eval_loader.generator.set_state(state['eval_loader'].cpu())
    if state['cuda']:
        assert torch.cuda.is_initialized(), 'Cannot restore CUDA state into an uninitialized CPU5 process'
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])
    assert canonical_state_hash(rng_state(loader, eval_loader)) == canonical_state_hash(state), 'RNG restore differs'


def canonical_state_hash(value):
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            array = item.detach().cpu().contiguous().numpy()
            digest.update(b'tensor' + str(item.dtype).encode() + repr(tuple(item.shape)).encode())
            digest.update(array.tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(b'ndarray' + item.dtype.str.encode() + repr(item.shape).encode() + item.tobytes())
        elif isinstance(item, dict):
            digest.update(b'dict' + str(len(item)).encode())
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                visit(child)
        elif isinstance(item, float):
            digest.update(b'float' + struct.pack('!d', item))
        elif isinstance(item, np.generic):
            digest.update(str(item.dtype).encode() + item.tobytes())
        else:
            digest.update(type(item).__name__.encode() + repr(item).encode() + b'\0')
    visit(value)
    return digest.hexdigest()


def state_equal(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(state_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(state_equal(x, y) for x, y in zip(a, b))
    return a == b


def fixed_output_lr_factors(width, dtype, seed, spread, seed_offset):
    """Create mean-one positive output factors without changing global RNG."""
    values = torch.logspace(math.log10(1.0 / spread), math.log10(spread),
                           width, dtype=torch.float64)
    values = values / values.mean()
    generator = torch.Generator(device="cpu")
    generator.manual_seed((seed + seed_offset) % (2**63))
    permutation = torch.randperm(width, generator=generator)
    return values[permutation].to(dtype=dtype).reshape(width, 1)


def rank_power_sorted_lr_factors(width, distribution):
    """Unnormalised fixed rank-power factors, matching reference log spread.

    reference_q describes the baseline log standard deviation; its reciprocal
    bounds are not the actual support of the transformed distribution.
    """
    if width == 1:
        return torch.ones(1, dtype=torch.float64)
    u = torch.linspace(-1.0, 1.0, width, dtype=torch.float64)
    transformed = u.sign() * u.abs().pow(distribution["power"])
    log_g = (distribution["log_spread_ratio"] * math.log(distribution["reference_q"])
             * u.std(unbiased=False) / transformed.std(unbiased=False) * transformed)
    return torch.exp(log_g)


def fixed_hidden_lr_factors(width, dtype, seed, distribution, recurrent_permutation):
    """Static hidden-row factors, preserving the supplied recurrent assignment."""
    q = distribution["hidden_q"]
    values = torch.logspace(math.log10(1.0 / q), math.log10(q), width, dtype=torch.float64)
    values = values / values.mean()
    relationship = distribution["relationship"]
    if relationship == "independent":
        generator = torch.Generator(device="cpu")
        generator.manual_seed((seed + distribution["independent_seed_offset"]) % (2**63))
        permutation = torch.randperm(width, generator=generator)
    else:
        permutation = recurrent_permutation
        if relationship == "opposed":
            values = values.flip(0)
        elif relationship != "aligned":
            raise ValueError("Unknown fixed hidden/recurrent rank relationship")
    return values[permutation].to(dtype=dtype).reshape(width, 1)


def two_group_sorted_lr_factors(width, distribution):
    """Two fixed positive recurrent-LR groups before common mean normalisation."""
    count, ratio = distribution["high_count"], distribution["high_low_ratio"]
    if type(count) is not int or not 0 < count < width:
        raise ValueError(f"两组倍率配置的高倍率神经元数 {count} 必须小于隐藏层宽度 {width}")
    if not math.isfinite(ratio) or ratio <= 1:
        raise ValueError("Two-group high/low ratio must be finite and greater than one")
    low = width / ((width - count) + count * ratio)
    values = torch.full((width,), low, dtype=torch.float64)
    values[-count:] = ratio * low
    return values


def initial_weight_norm_lr_ranks(hidden_weight, recurrent_weight, distribution):
    """Read existing fresh weights once; return fixed ranks without RNG use."""
    metric_name = distribution["metric"]
    hidden_norm = recurrent_norm = None
    if metric_name in ("hidden", "product"):
        hidden_norm = torch.linalg.vector_norm(
            hidden_weight.detach().to(device="cpu", dtype=torch.float64), ord=2, dim=1)
    if metric_name in ("recurrent", "product"):
        recurrent_norm = torch.linalg.vector_norm(
            recurrent_weight.detach().to(device="cpu", dtype=torch.float64), ord=2, dim=1)
    if metric_name == "hidden":
        metric = hidden_norm
    elif metric_name == "recurrent":
        metric = recurrent_norm
    elif metric_name == "product":
        if hidden_norm.shape != recurrent_norm.shape or bool(hidden_norm.mean() <= 0) or bool(recurrent_norm.mean() <= 0):
            raise ValueError("Initial norm-product requires matching positive norm means")
        metric = (hidden_norm / hidden_norm.mean()) * (recurrent_norm / recurrent_norm.mean())
    else:
        raise ValueError("Unknown initial-weight norm metric")
    if not bool(torch.isfinite(metric).all()):
        raise ValueError("Initial weight norm metric must be finite")
    order = torch.argsort(metric, stable=True)
    ascending_rank = torch.argsort(order, stable=True)
    if distribution["direction"] == "ascending":
        assigned_rank = ascending_rank
    elif distribution["direction"] == "descending":
        assigned_rank = metric.numel() - 1 - ascending_rank
    else:
        raise ValueError("Unknown initial norm rank direction")
    record = dict(distribution, width=int(metric.numel()),
        initial_metric_values=metric.tolist(), ascending_rank=ascending_rank.tolist(),
        assigned_rank=assigned_rank.tolist(), initial_metric_min=float(metric.min()),
        initial_metric_mean=float(metric.mean()), initial_metric_max=float(metric.max()),
        initial_hidden_norm_mean=(float(hidden_norm.mean()) if hidden_norm is not None else None),
        initial_recurrent_norm_mean=(float(recurrent_norm.mean()) if recurrent_norm is not None else None),
        source_fields={"hidden": "layers[0].weight", "recurrent": "recurrent_layer.weight"},
        arithmetic_dtype="float64", arithmetic_device="cpu",
        tie_rule="stable ascending metric order, then neuron index; descending reverses the resulting ranks",
        computed_once_during_normal_fresh_construction=True, fixed_for_all_epochs=True,
        generation_uses_training_data=False, generation_uses_learned_weights=False,
        generation_uses_random_generator=False)
    return assigned_rank, record


def swap_fixed_lr_assignments(base_permutation, seed, distribution):
    """Swap disjoint neuron-to-LR assignments; never read or modify weights."""
    pair_count = distribution["pair_count"]
    width = int(base_permutation.numel())
    if type(pair_count) is not int or not 0 < 2 * pair_count <= width:
        raise ValueError("Invalid fixed LR swap pair count")
    pairing_seed = (seed + distribution["pairing_seed_offset"]) % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(pairing_seed)
    pairing_order = torch.randperm(width, generator=generator)
    pairs = pairing_order[:2 * pair_count].reshape(pair_count, 2)
    swapped = base_permutation.clone()
    swapped[pairs[:, 0]] = base_permutation[pairs[:, 1]]
    swapped[pairs[:, 1]] = base_permutation[pairs[:, 0]]
    record = dict(distribution,
        base_generator_seed=(seed + distribution["base_seed_offset"]) % (2**63),
        pairing_generator_seed=pairing_seed, swap_pairs=pairs.tolist(),
        actual_changed_count=int((swapped != base_permutation).sum()),
        pairing_is_disjoint=True, same_seed_pair_counts_use_nested_prefix=True,
        fixed_for_all_epochs=True, generation_uses_data=False,
        operation="Swap only fixed neuron-to-LR assignments, never model learning weights")
    return swapped, record


def fixed_output_helmert_factors(width, dtype, seed, distribution):
    """One fixed ten-dimensional Helmert direction, using a shared private permutation."""
    k, epsilon = distribution["k"], distribution["epsilon"]
    sign = distribution.get("sign", 1)
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("Helmert sign must be +1 or -1")
    if width != 10 or type(k) is not int or not 1 <= k < width:
        raise ValueError("Helmert output profiles require width10 and k1..9")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Helmert epsilon must be positive and finite")
    direction = torch.zeros(width, dtype=torch.float64)
    denominator = math.sqrt(k * (k + 1))
    direction[:k] = 1.0 / denominator
    direction[k] = -k / denominator
    generator_seed = (seed + distribution["seed_offset"]) % (2**63)
    generator = torch.Generator(device="cpu").manual_seed(generator_seed)
    permutation = torch.randperm(width, generator=generator)
    permuted_direction = direction[permutation]
    signed_direction = sign * permuted_direction
    multipliers = (1.0 + sign * epsilon * permuted_direction).to(dtype=dtype).reshape(width, 1)
    if not bool((multipliers > 0).all()):
        raise ValueError("Helmert factors must stay positive")
    record = dict(distribution, sign=sign, generator_seed=generator_seed, permutation=permutation.tolist(),
        unpermuted_direction=direction.tolist(), permuted_direction=permuted_direction.tolist(),
        signed_direction=signed_direction.tolist(),
        actual_multiplier_vector=multipliers.reshape(-1).tolist(),
        actual_multiplier_mean=float(multipliers.to(torch.float64).mean()),
        fixed_for_all_epochs=True, generation_uses_data=False,
        search_scope="One signed Helmert direction per profile; not all linear combinations")
    return multipliers, record


class HeterogeneousSNN(BioNormSNN):
    """One immutable hidden-neuron vector owns all three weight LR maps."""

    PROFILE_RANGES = {"shared_hidden_logspace": (1.0, None)}
    INITIAL_NORM_PROFILE_CONFIG = {}
    POLICY_VERSION = 3

    def __init__(self, cfg, lr_policy):
        allowed = {"kind", "profile", "b_ratio", "b_permutation_seed"}
        if not isinstance(lr_policy, Mapping) or set(lr_policy) != allowed:
            raise ValueError("Only one shared hidden b policy is accepted; no input/output neuron factors")
        if lr_policy["kind"] != "fixed" or lr_policy["profile"] != "shared_hidden_logspace":
            raise ValueError("A fixed shared_hidden_logspace policy is required")
        ratio, perm_seed = lr_policy["b_ratio"], lr_policy["b_permutation_seed"]
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 1:
            raise ValueError("b_ratio must be finite and >= 1")
        if type(perm_seed) is not int or not 0 <= perm_seed < 2**63:
            raise ValueError("b_permutation_seed must be an integer in [0, 2**63)")
        if (len(cfg.hidden_dims) != 1 or type(cfg.hidden_dims[0]) is not int
                or not 1 <= cfg.hidden_dims[0] <= 1000
                or cfg.input_dim != 784 or cfg.num_classes != 10):
            raise ValueError("This search fixes input784, single hidden layer in [1, 1000], output10")
        if cfg.output_rule != "first_spike_rstdp" or cfg.readout != "first_spike":
            raise ValueError("The original first-spike R-STDP rule is required")
        if cfg.lr_decay_every != 0 or cfg.adaptive_sparsity_by_train_acc:
            raise ValueError("Learning rates and k must remain fixed throughout training")
        super().__init__(cfg)
        self.lr_policy = copy.deepcopy(dict(lr_policy))
        self._uniform_profile = False
        self._manual_hidden_zeros = False
        width = cfg.hidden_dims[0]
        values = torch.exp(torch.linspace(0.0, math.log(ratio), width, dtype=torch.float64))
        values /= values.mean()
        permutation = torch.randperm(width, generator=torch.Generator().manual_seed(perm_seed))
        base = values[permutation].to(dtype=self.layers[0].weight.dtype)
        if not torch.isfinite(base).all() or not bool((base > 0).all()):
            raise ValueError("b is not representable as finite positive model values")
        self.register_buffer("hidden_base_b", base)
        for coefficient in (*cfg.lrs, cfg.recurrent_lr):
            if not torch.isfinite(coefficient * base).all():
                raise ValueError("Effective fixed learning rates overflow")

    @property
    def hidden_lr_multipliers(self):
        return self.hidden_base_b[:, None]

    @property
    def recurrent_lr_multipliers(self):
        return self.hidden_base_b[:, None]

    @property
    def output_lr_multipliers(self):
        return self.hidden_base_b[None, :]

    def get_extra_state(self):
        state = super().get_extra_state()
        state["heterogeneous_lr_version"] = self.POLICY_VERSION
        state["heterogeneous_lr_policy"] = copy.deepcopy(self.lr_policy)
        return state

    def _validate_policy_state(self, state):
        if (not isinstance(state, Mapping)
                or state.get("heterogeneous_lr_version") != self.POLICY_VERSION
                or state.get("heterogeneous_lr_policy") != self.lr_policy):
            raise ValueError("Checkpoint fixed hidden b policy differs")

    def set_extra_state(self, state):
        self._validate_policy_state(state)
        super().set_extra_state(state)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self._validate_policy_state(state_dict.get("_extra_state"))
        incoming = state_dict.get("hidden_base_b")
        if (not torch.is_tensor(incoming) or incoming.shape != self.hidden_base_b.shape
                or incoming.dtype != self.hidden_base_b.dtype
                or not torch.equal(incoming.detach().cpu(), self.hidden_base_b.detach().cpu())):
            raise ValueError("Checkpoint immutable hidden b vector differs")
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def learning_rate_profile_summary(self):
        b = self.hidden_base_b.detach().cpu().double()
        return dict(policy=self.lr_policy, minimum=float(b.min()), maximum=float(b.max()),
                    mean=float(b.mean()), ratio=float(b.max()/b.min()), neurons=b.numel())

    def fixed_neuron_learning_rate_record(self):
        b = self.hidden_base_b.detach().cpu()
        groups = {}
        for name, scalar, axis, factors in (
                ("hidden", self.cfg.lrs[0], "post_hidden_row", self.hidden_lr_multipliers),
                ("recurrent", self.cfg.recurrent_lr, "post_hidden_row", self.recurrent_lr_multipliers),
                ("output", self.cfg.lrs[-1], "pre_hidden_column", self.output_lr_multipliers)):
            lr = (scalar * factors).detach().cpu().double()
            groups[name] = dict(coefficient=scalar, hidden_axis=axis, broadcast_shape=list(factors.shape),
                                effective_lr_min=float(lr.min()), effective_lr_max=float(lr.max()),
                                effective_lr_mean=float(lr.mean()))
        return dict(**self.learning_rate_profile_summary(), b_vector=b.tolist(),
                    b_sha256=hashlib.sha256(b.numpy().tobytes()).hexdigest(),
                    generator=f"float64 exp(linspace(0,log(ratio),{b.numel()})); arithmetic mean normalize; private torch randperm; cast float32",
                    fixed_for_all_epochs=True, input_neuron_factors=False, output_neuron_factors=False,
                    generation_uses_data=False, groups=groups)

    @torch.no_grad()
    def _update_first_spike_output(self, details, targets, lr, beta, coefficient):
        return super()._update_first_spike_output(
            details, targets, lr * self.output_lr_multipliers, beta, coefficient)

    @torch.no_grad()
    def feedforward_update(self, details, targets, epoch_index):
        if getattr(self, "_frozen_lock", False):
            raise AssertionError("Frozen evaluation attempted learning")
        if self._uniform_profile:
            return super().feedforward_update(details, targets, epoch_index)
        if not self.training:
            raise RuntimeError("Updates require model.train() mode")
        probs = details["probs"]
        pred = details.get("predictions")
        if pred is None:
            raise ValueError("First-spike updates require explicit predictions including silence")
        correct = (pred >= 0) & (pred == targets)
        if self.cfg.in_err_ach > 0.0:
            hidden_mod = torch.where(
                correct,
                probs.new_full((), self.cfg.global_reward_pos),
                probs.new_full((), self.cfg.in_err_ach * self.cfg.global_reward_pos),
            )
        else:
            hidden_mod = correct.to(probs.dtype) * self.cfg.global_reward_pos
        posts = details["hidden"] + [probs]
        coefficient = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        lrs_this_step = self.learning_rates(epoch_index)
        if self.cfg.rpe_rival_tau > 0.0 and pred.shape[0] == 1 and bool(correct.all()):
            gap = float(details["decision_rival_gap"][0].item())
            rpe_scale = max(self.cfg.rpe_min_floor, math.exp(-gap / self.cfg.rpe_rival_tau))
            lrs_this_step = [lr * rpe_scale for lr in lrs_this_step]
        for index, (layer, pre, post, lr, beta) in enumerate(zip(
            self.layers, details["pre"], posts, lrs_this_step, self.cfg.oja_betas
        )):
            if lr == 0:
                continue
            if index == self.num_hidden:
                self._update_first_spike_output(details, targets, lr, beta, coefficient)
                continue
            if (targets.numel() == 1 and self.norm_modes[index] == "oja"
                    and not self.cfg.monitor_hebb_balance and not self._manual_hidden_zeros):
                if not bool(hidden_mod.any()):
                    continue
                rows = post[0].nonzero(as_tuple=True)[0]
                if index == 0 and self.cfg.port_split_frac > 0.0:
                    _, out_only_sl_0 = self._port_slices()
                    if out_only_sl_0 is not None:
                        rows = rows[rows < out_only_sl_0.start]
                if rows.numel():
                    old = layer.weight.index_select(0, rows)
                    delta, hebb, _ = oja_delta(pre, post.index_select(1, rows), hidden_mod,
                                               old, beta, coefficient)
                    row_lr = lr * self.hidden_lr_multipliers.index_select(0, rows)
                    if index == 0 and self.cfg.in_winner_spec > 0.0:
                        lsv = details["last_step_v"][0].index_select(0, rows)
                        max_hc_v = float(lsv.max().item())
                        rel_v = (lsv / max_hc_v).clamp_min(0.0) if max_hc_v > 1e-6 else torch.ones_like(lsv)
                        r2 = rel_v * rel_v
                        spec_gate = ((1.0 - self.cfg.in_winner_spec) + self.cfg.in_winner_spec * (r2 * r2))[:, None]
                        row_lr = row_lr * spec_gate
                    candidate = old + delta * row_lr
                    if not (torch.isfinite(hebb).all() and torch.isfinite(delta).all()
                            and torch.isfinite(candidate).all()):
                        raise FloatingPointError("Hidden sparse Hebb/Oja update contains NaN/Inf")
                    layer.weight.index_copy_(0, rows, candidate)
                    if index == 0 and self.cfg.port_split_frac > 0.0:
                        _, out_only_sl = self._port_slices()
                        if out_only_sl is not None:
                            layer.weight[out_only_sl, :] = 0.0
                continue
            result = oja_delta(pre, post, hidden_mod, layer.weight, beta, coefficient)
            if result is None:
                hebb = torch.zeros_like(layer.weight)
                delta = hebb
            else:
                oja, hebb, _ = result
                delta = oja if self.norm_modes[index] == "oja" else hebb
            row_lr = lr * self.hidden_lr_multipliers
            if index == 0 and self.cfg.in_winner_spec > 0.0 and targets.numel() == 1:
                act_m = post[0] > 0
                if self.cfg.port_split_frac > 0.0:
                    _, oo_sl = self._port_slices()
                    if oo_sl is not None:
                        act_m = act_m.clone()
                        act_m[oo_sl] = False
                if bool(act_m.any()):
                    lsv_all = details["last_step_v"][0]
                    max_hc_v = float(lsv_all[act_m].max().item())
                    rel_v = (lsv_all / max_hc_v).clamp_min(0.0) if max_hc_v > 1e-6 else torch.ones_like(lsv_all)
                    r2 = rel_v * rel_v
                    spec_vec = torch.where(act_m, (1.0 - self.cfg.in_winner_spec) + self.cfg.in_winner_spec * (r2 * r2), torch.ones_like(lsv_all))
                    row_lr = row_lr * spec_vec[:, None]
            learning_change = hebb * row_lr
            candidate = layer.weight + delta * row_lr
            if not (torch.isfinite(hebb).all() and torch.isfinite(delta).all()
                    and torch.isfinite(candidate).all()):
                raise FloatingPointError("Hidden Hebb/Oja update contains NaN/Inf")
            candidate = self._apply_stabilization(index, candidate, details["raw_hidden"][index])
            if self._manual_hidden_zeros:
                candidate = torch.where(self.hidden_lr_multipliers != 0, candidate, layer.weight)
            if not torch.isfinite(candidate).all():
                raise FloatingPointError("Hidden stabilization contains NaN/Inf")
            change = candidate - layer.weight
            stabilization_change = change - learning_change
            if self.cfg.monitor_hebb_balance:
                relative = change.norm(dim=1) / layer.weight.norm(dim=1).clamp_min(1e-12)
                if not torch.isfinite(relative).all():
                    raise FloatingPointError("Hidden relative update contains NaN/Inf")
                row = self.hebb_monitor[index]
                row["steps"] += 1
                row["learning_abs_sum"] += float(learning_change.abs().mean())
                row["stabilization_abs_sum"] += float(stabilization_change.abs().mean())
                row["update_abs_sum"] += float(change.abs().mean())
                row["relative_update_mean_sum"] += float(relative.mean())
                row["relative_update_max"] = max(row["relative_update_max"], float(relative.max()))
            layer.weight.copy_(candidate)
            if index == 0 and self.cfg.port_split_frac > 0.0:
                _, out_only_sl = self._port_slices()
                if out_only_sl is not None:
                    layer.weight[out_only_sl, :] = 0.0
        self._update_recurrent(details, targets, epoch_index)

    @torch.no_grad()
    def _update_recurrent(self, details, targets, epoch_index):
        if getattr(self, "_frozen_lock", False):
            raise AssertionError("Frozen evaluation attempted learning")
        if self._uniform_profile:
            return super()._update_recurrent(details, targets, epoch_index)
        if not self.training:
            raise RuntimeError("Recurrent updates require training mode")
        lr = self.recurrent_learning_rate(epoch_index)
        if lr == 0 or self.cfg.global_reward_pos == 0:
            return
        if self.cfg.post_onset_hops > 0:
            self._apply_post_onset_recurrent_plasticity(details, targets, lr, self.recurrent_lr_multipliers)
            return
        pred = details["predictions"]
        correct = (pred >= 0) & (pred == targets)
        if not bool(correct.any()):
            if self.cfg.rec_err_apical > 0.0:
                self._apply_recurrent_error_apical(details, targets, lr, self.recurrent_lr_multipliers)
            return
        pre = details["recurrent_pre_spikes"]
        post = details["recurrent_post_spikes"]
        expected_shape = (self.cfg.num_steps, len(pred), self.cfg.hidden_dims[0])
        if tuple(pre.shape) != expected_shape or tuple(post.shape) != expected_shape:
            raise ValueError("Recurrent learning requires full padded causal event sequences")
        if not torch.isfinite(pre).all() or not torch.isfinite(post).all():
            raise FloatingPointError("Recurrent causal event sequences contain NaN/Inf")
        used_steps = details["simulated_steps"]
        pre = pre[:used_steps, correct]
        post = post[:used_steps, correct]
        step_scale = None
        if self.cfg.rec_oja_idle_gamma != 1.0:
            has_pre = pre.ne(0).any(dim=2, keepdim=True).to(pre.dtype)
            step_scale = has_pre + self.cfg.rec_oja_idle_gamma * (1.0 - has_pre)
        has_rec_pre = bool(pre.ne(0).any())
        if self.cfg.rec_ne_boost > 0.0 and has_rec_pre:
            lr = lr * (1.0 + self.cfg.rec_ne_boost)
        if self.cfg.rec_surprise_boost > 0.0 and has_rec_pre and len(pred) == 1:
            gap = float(details["decision_rival_gap"][0].item())
            tau = self.cfg.rpe_rival_tau if self.cfg.rpe_rival_tau > 0.0 else 0.68
            lr = lr * (1.0 + self.cfg.rec_surprise_boost * math.exp(-gap / tau))
        weight = 1.0 / details["effective_steps"][correct].to(pre.dtype)
        weight = weight * (self.cfg.global_reward_pos / int(correct.sum()))
        sparse_rows = targets.numel() == 1 and not self.cfg.monitor_hebb_balance
        current_weight = self.recurrent_layer.weight
        row_factors = self.recurrent_lr_multipliers
        if sparse_rows:
            rows = post.ne(0).any(dim=(0, 1)).nonzero(as_tuple=True)[0]
            if not rows.numel():
                return
            post = post.index_select(2, rows)
            current_weight = current_weight.index_select(0, rows)
            row_factors = row_factors.index_select(0, rows)
        flat_post = (post * weight[None, :, None]).reshape(-1, post.shape[-1])
        flat_pre = pre.reshape(-1, pre.shape[-1])
        coefficient = self.cfg.hebb_a_plus - self.cfg.hebb_a_minus
        hebb = coefficient * (flat_post.T @ flat_pre)
        if step_scale is not None:
            damp_rate = (post.square() * step_scale * weight[None, :, None]).sum(dim=(0, 1))
        else:
            damp_rate = (post.square() * weight[None, :, None]).sum(dim=(0, 1))
        damp = coefficient * self.cfg.recurrent_oja_beta * damp_rate[:, None] * current_weight
        if not self.cfg.recurrent_allow_self_connections and not sparse_rows:
            hebb.fill_diagonal_(0.0)
        row_lr = lr * row_factors
        candidate = current_weight + row_lr * (hebb - damp)
        if self.cfg.rec_err_apical > 0.0 or self.cfg.rec_signed_limit > 0.0:
            candidate = candidate.clamp(-self.cfg.rec_signed_limit, self.cfg.rstdp_weight_max)
        if not self.cfg.recurrent_allow_self_connections:
            if sparse_rows:
                candidate[torch.arange(rows.numel(), device=rows.device), rows] = 0.0
            else:
                candidate.fill_diagonal_(0.0)
        if not torch.isfinite(candidate).all():
            raise FloatingPointError("Recurrent Hebb/Oja update contains NaN/Inf")
        if sparse_rows:
            self.recurrent_layer.weight.index_copy_(0, rows, candidate)
            if self.cfg.rec_homeo_floor > 0.0:
                rw = self.recurrent_layer.weight
                row_l1 = rw.abs().sum(dim=1)
                floor_target = self.recurrent_layer.l1_budget * self.cfg.rec_homeo_floor
                need_boost = row_l1 < floor_target
                if bool(need_boost.any()):
                    log_ratio = (floor_target.clamp_min(1e-12).log() - (row_l1 + 1e-12).log()).clamp(0.0, 2.0)
                    scale = torch.where(need_boost, (0.025 * log_ratio).exp(), torch.ones_like(row_l1))
                    rw.mul_(scale[:, None])
                    if not self.cfg.recurrent_allow_self_connections:
                        rw.fill_diagonal_(0.0)
            return
        if self.cfg.rec_homeo_floor > 0.0:
            row_l1 = candidate.abs().sum(dim=1)
            floor_target = self.recurrent_layer.l1_budget * self.cfg.rec_homeo_floor
            need_boost = row_l1 < floor_target
            if bool(need_boost.any()):
                log_ratio = (floor_target.clamp_min(1e-12).log() - (row_l1 + 1e-12).log()).clamp(0.0, 2.0)
                scale = torch.where(need_boost, (0.025 * log_ratio).exp(), torch.ones_like(row_l1))
                candidate = candidate * scale[:, None]
                if not self.cfg.recurrent_allow_self_connections:
                    candidate.fill_diagonal_(0.0)
        if self.cfg.monitor_hebb_balance:
            learning_change = row_lr * hebb
            change = candidate - current_weight
            relative = change.norm(dim=1) / current_weight.norm(dim=1).clamp_min(1e-12)
            if not torch.isfinite(relative).all():
                raise FloatingPointError("Recurrent relative update contains NaN/Inf")
            row = self.recurrent_hebb_monitor
            row["steps"] += 1
            row["learning_abs_sum"] += float(learning_change.abs().mean())
            row["stabilization_abs_sum"] += float((change - learning_change).abs().mean())
            row["update_abs_sum"] += float(change.abs().mean())
            row["relative_update_mean_sum"] += float(relative.mean())
            row["relative_update_max"] = max(row["relative_update_max"], float(relative.max()))
        current_weight.copy_(candidate)


# 冻结评估、轮末保存和运行入口。


# 历史检查点格式标识；每次运行的样本数取自实际数据加载器。
FORMAT = 'mnist_recurrent_capacity500_v1'


def pin_epoch(checkpoint, out, epoch):
    snapshot = Path(out) / f"epoch_{epoch:03d}_model.pt"
    staging = snapshot.with_suffix(".tmp")
    staging.unlink(missing_ok=True)
    try:
        os.link(checkpoint, staging)
    except OSError:
        shutil.copyfile(checkpoint, staging)
    os.replace(staging, snapshot)


def stop_file_exists(out):
    out = Path(out)
    return (out / 'STOP').exists() or (out.parent / 'STOP').exists()


OUTPUT_UPDATE_COUNTER_KEYS = (
    'successful_output_update_calls', 'active_row_update_events',
    'target_correction_samples',
)


def output_update_counts(model):
    return {key: model.output_update_counters[key] for key in OUTPUT_UPDATE_COUNTER_KEYS}


def committed_output_update_counts(history):
    return {key: sum(row['output_update_counts'][key] for row in history)
            for key in OUTPUT_UPDATE_COUNTER_KEYS}


def write_json(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    if compact:
        payload = json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
    else:
        payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    temp.write_bytes(payload)
    os.replace(temp, path)
    return hashlib.sha256(payload).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


LOADED_CODE_IDENTITY = {
    'standalone_script_sha256': file_hash(__file__),
    'source_trainer_sha256': 'ed38ccd80e00546b8f4049a2576efa760b6354a7fee32a8d62c59994ade669da',
    'source_observer_sha256': '4a2c41e7519d2c0ec8d3faf8dcc248523ce47417a559ae349971cec81f75a8df',
    'runtime': {
        'python': sys.version, 'torch': str(torch.__version__),
        'torchvision': str(sys.modules['torchvision'].__version__), 'numpy': str(np.__version__),
        'torch_build_sha256': hashlib.sha256(torch.__config__.show().encode()).hexdigest(),
    },
}


def code_identity():
    # Bind checkpoints and eval workers to the implementation loaded by this process.
    return copy.deepcopy(LOADED_CODE_IDENTITY)


def configure(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def configuration(spec, seed, threads, data_root):
    values = copy.deepcopy(spec["overrides"])
    values.update(seed=seed, cpu_threads=threads, data_root=str(data_root))
    cfg = Config(**values)
    validate_epoch_parameters(spec.get("epoch_parameters", []), asdict(cfg))
    return cfg


def validate_epoch_parameters(schedule, initial_config):
    """This engine accepts only rates fixed for the complete run."""
    if schedule != [] or initial_config.get('lr_decay_every', 0) != 0:
        raise ValueError('Epoch-dependent learning rates and LR decay are forbidden')


def maybe_compress_sparsity(model, cfg, train_acc, best_train_acc, plateau_epochs):
    """调度在本轮验证和最佳模型保存后执行，下轮使用新 k。"""
    improved = train_acc > best_train_acc + cfg.train_acc_improve_tol
    best_train_acc = max(best_train_acc, train_acc)
    if not cfg.adaptive_sparsity_by_train_acc or not model.num_hidden:
        return best_train_acc, 0, "disabled"
    if model.sparsity_recovering:
        recovered = [
            min(initial, current + (initial - minimum) / cfg.sparsity_recovery_epochs)
            for current, initial, minimum in zip(
                model.current_k_wta_sparsities, cfg.k_wta_sparsities, cfg.min_k_wta_sparsities
            )
        ]
        model.set_k_wta_sparsities(recovered)
        if all(v >= initial - 1e-12 for v, initial in zip(recovered, cfg.k_wta_sparsities)):
            model.set_k_wta_sparsities(cfg.k_wta_sparsities)
            model.sparsity_recovering = False
            return best_train_acc, 0, "recovery_finished"
        return best_train_acc, 0, "recovering"
    plateau_epochs = 0 if improved else plateau_epochs + 1
    if plateau_epochs < cfg.sparsity_patience_epochs:
        return best_train_acc, plateau_epochs, "hold"
    if all(
        v <= minimum + 1e-12
        for v, minimum in zip(model.current_k_wta_sparsities, cfg.min_k_wta_sparsities)
    ):
        model.sparsity_recovering = True
        # 与原调度一致：触发回升的当轮立即执行第一个增量。
        model.set_k_wta_sparsities([
            min(initial, current + (initial - minimum) / cfg.sparsity_recovery_epochs)
            for current, initial, minimum in zip(
                model.current_k_wta_sparsities, cfg.k_wta_sparsities, cfg.min_k_wta_sparsities
            )
        ])
        return best_train_acc, 0, "recovery_started"
    model.set_k_wta_sparsities([
        max(minimum, current * cfg.sparsity_compress_factor)
        for current, minimum in zip(model.current_k_wta_sparsities, cfg.min_k_wta_sparsities)
    ])
    return best_train_acc, 0, "compressed"


def epoch_configuration(initial_config, schedule, epoch):
    """Full expected config at a completed or upcoming one-based epoch."""
    values = copy.deepcopy(initial_config)
    for phase in schedule:
        if phase['epoch'] > epoch:
            break
        values.update({key: copy.deepcopy(value) for key, value in phase.items() if key != 'epoch'})
    return values


def apply_epoch_parameters(cfg, initial_config, schedule, epoch):
    values = epoch_configuration(initial_config, schedule, epoch)
    # BioNormSNN reads cfg.lrs/cfg.recurrent_lr on every update; there is no
    # scalar LR cache. Immutable neuron-specific multiplier buffers stay fixed.
    cfg.lrs = values['lrs']
    cfg.recurrent_lr = values['recurrent_lr']
    return max([1] + [phase['epoch'] for phase in schedule if phase['epoch'] <= epoch])


def loaders(cfg, test_batch_size=32, frozen_batch_size=1):
    need_dl = not (Path(cfg.data_root) / "MNIST" / "raw").is_dir()
    if need_dl:
        Path(cfg.data_root).mkdir(parents=True, exist_ok=True)
    dataset = MNIST(cfg.data_root, train=True, download=need_dl)
    test = MNIST(cfg.data_root, train=False, download=need_dl)
    assert len(dataset) == 60000 and len(test) == 10000
    train_size = cfg.train_size
    if not 1 <= train_size <= len(dataset):
        raise ValueError('train_size 超出 MNIST 训练集范围')
    split_generator = torch.Generator().manual_seed(cfg.split_seed)
    indices = torch.randperm(len(dataset), generator=split_generator)[:train_size].tolist()
    targets = dataset.targets[indices].clone()
    labels = targets.tolist()
    train_bytes = dataset.data[indices].contiguous()
    test_bytes = test.data.contiguous()
    identity = dict(indices=indices, labels=labels,
                    train_pixels_sha256=hashlib.sha256(train_bytes.numpy().tobytes()).hexdigest(),
                    test_pixels_sha256=hashlib.sha256(test_bytes.numpy().tobytes()).hexdigest(),
                    test_labels_sha256=hashlib.sha256(test.targets.numpy().tobytes()).hexdigest())
    train_set = TensorDataset(train_bytes[:, None].float().div_(255), targets)
    test_set = TensorDataset(test_bytes[:, None].float().div_(255), test.targets.clone())
    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(cfg.seed), num_workers=cfg.num_workers)
    frozen_loader = DataLoader(train_set, batch_size=frozen_batch_size, shuffle=False,
                               generator=torch.Generator().manual_seed(123456), num_workers=cfg.num_workers)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False,
                             generator=torch.Generator().manual_seed(987654), num_workers=cfg.num_workers)
    return train_loader, frozen_loader, test_loader, identity


def compact_metrics(value):
    return {k: v for k, v in value.items() if k != 'neuron_winner_rates'}


@torch.no_grad()
def frozen_evaluate(model, loader, backend=None, predictions=False, known_tensor_hash=None):
    old_mode, old_backend = model.training, model.cfg.forward_backend
    old_lock = getattr(model, "_frozen_lock", False)
    if backend is None:
        backend = old_backend
    rng_loader_before = loader.generator.get_state().clone() if getattr(loader, "generator", None) is not None else None
    rng_torch_before = torch.get_rng_state().clone()
    try:
        model.eval()
        model._frozen_lock = True
        model.cfg.forward_backend = backend
        meter = EpochMeter(model)
        predicted, labels = [], []
        for images, targets in resident_batches(loader):
            details = model(images, return_details=True)
            meter.add(details, targets)
            if predictions:
                predicted.extend(details['predictions'].tolist())
                labels.extend(targets.tolist())
        result = compact_metrics(meter.result())
        t_hash = known_tensor_hash if known_tensor_hash is not None else tensor_state_hash(model)
        result.update(correct=meter.correct, tensor_sha256=t_hash,
                      frozen=True, batch_size=loader.batch_size, backend=backend)
        if predictions:
            result.update(predictions=predicted, labels=labels)
        return result
    finally:
        model._frozen_lock = old_lock
        model.cfg.forward_backend = old_backend
        model.train(old_mode)
        torch.set_rng_state(rng_torch_before)
        if rng_loader_before is not None:
            loader.generator.set_state(rng_loader_before)


def save_checkpoint(path, model, cfg, spec, epoch, history, best, train, data_identity):
    save_pt(Path(path), dict(format=FORMAT, model=model.state_dict(), config=asdict(cfg),
                               spec=spec, epoch=epoch, history=history, best=best,
                               rng=rng_state(train), data_identity=data_identity,
                               code_identity=code_identity()))


_TEST_DATA = None


def initialize_test_process(data_root, expected_identity):
    global _TEST_DATA
    if code_identity() != expected_identity:
        raise RuntimeError("Official evaluator script or runtime mismatch")
    configure(1)
    raw = MNIST(data_root, train=False, download=False)
    assert len(raw) == 10000
    _TEST_DATA = TensorDataset(raw.data[:, None].float().div_(255), raw.targets)


def test_shard(config, policy, state, begin, end, batch_size):
    cfg = Config(**dict(config, cpu_threads=1))
    if policy["profile"] in HeterogeneousSNN.INITIAL_NORM_PROFILE_CONFIG:
        # The training worker seeds Torch immediately before metadata-only
        # loaders and its single model construction. Reproduce that RNG entry
        # state for this already-required test model, then restore child RNG.
        # No extra model is constructed and strict immutable-buffer checks stay on.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            model = HeterogeneousSNN(cfg, policy)
    else:
        model = HeterogeneousSNN(cfg, policy)
    model.load_state_dict(state)
    loader = DataLoader(Subset(_TEST_DATA, range(begin, end)), batch_size=batch_size,
                        num_workers=0, shuffle=False,
                        generator=torch.Generator().manual_seed(987654 + begin))
    result = frozen_evaluate(model, loader)
    result.update(begin=begin, end=end)
    return result


class OfficialTestEvaluator:
    """Read-only test processes; parent owns all learning.

    Shard boundaries are aligned to batches, so process count cannot change the
    batch geometry or floating point kernels used by test evaluation.
    """
    def __init__(self, data_root, workers=3):
        if type(workers) is not int or workers < 0:
            raise ValueError('eval_processes 必须是非负整数')
        self.data_root, self.workers, self.pool = data_root, workers, None
        self.parent_identity = code_identity()

    def evaluate(self, model, loader):
        if not self.workers:
            return frozen_evaluate(model, loader)
        samples, batches = len(loader.dataset), len(loader)
        workers = min(self.workers, batches, os.cpu_count() or 1)
        if os.name == 'nt':
            workers = min(workers, 61)  # ProcessPoolExecutor limit on Windows.
        if self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=workers,
                        mp_context=multiprocessing.get_context('spawn'),
                        initializer=initialize_test_process, initargs=(self.data_root, self.parent_identity))
        before = canonical_state_hash(model.state_dict())
        rng = rng_state()
        state = copy.deepcopy(model.state_dict())
        boundaries = [(batches * i // workers) * loader.batch_size for i in range(workers)] + [samples]
        futures = [self.pool.submit(test_shard, asdict(model.cfg), model.lr_policy,
                   state, boundaries[i], boundaries[i + 1], loader.batch_size)
                   for i in range(workers)]
        shards = [future.result() for future in futures]
        assert canonical_state_hash(model.state_dict()) == before
        assert state_equal(rng, rng_state()), 'Parallel test changed parent RNG'
        assert sum(shard['samples'] for shard in shards) == samples
        correct = sum(shard['correct'] for shard in shards)
        return dict(samples=samples, correct=correct, acc=correct * 100 / samples, frozen=True,
                    batch_size=loader.batch_size, backend=model.cfg.forward_backend, processes=workers,
                    tensor_sha256=tensor_state_hash(model), evaluator_code_identity=self.parent_identity,
                    shards=shards)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)




@torch.no_grad()
def run_capacity_probes(model, frozen_loader, clean_comparison, data_identity, epoch):
    """Evaluate fixed-seed noisy/occluded attractor basin recall and exact Hop>=2/3 causal ablations."""
    tensor_hash = clean_comparison.get("tensor_sha256") or tensor_state_hash(model)
    mode_before = model.training
    rec_enabled_before = model.cfg.recurrent_forward_enabled
    max_hops_before = model.cfg.max_recurrent_hops
    labels = data_identity["labels"]
    n_img = len(labels)
    cached_pert = getattr(frozen_loader, "_cached_pert_loaders", None)
    if cached_pert is None or cached_pert[0] != n_img:
        images, targets = frozen_loader.dataset.tensors
        g = torch.Generator().manual_seed(20261214)
        flip_mask = torch.rand(images.shape, generator=g) < 0.15
        rand_vals = torch.rand(images.shape, generator=g)
        gauss = torch.randn(images.shape, generator=g) * 0.15
        noisy15_imgs = (torch.where(flip_mask, rand_vals, images) + gauss).clamp(0.0, 1.0)

        occ_imgs = images.clone()
        r0 = torch.randint(6, 15, (images.shape[0],), generator=g)
        c0 = torch.randint(6, 15, (images.shape[0],), generator=g)
        for idx_i in range(images.shape[0]):
            ri, ci = int(r0[idx_i].item()), int(c0[idx_i].item())
            occ_imgs[idx_i, :, ri:ri + 8, ci:ci + 8] = 0.0

        bsize = frozen_loader.batch_size
        noisy15_loader = DataLoader(TensorDataset(noisy15_imgs, targets), batch_size=bsize, shuffle=False,
                                    generator=torch.Generator().manual_seed(123456), num_workers=0)
        occ_loader = DataLoader(TensorDataset(occ_imgs, targets), batch_size=bsize, shuffle=False,
                                generator=torch.Generator().manual_seed(123456), num_workers=0)
        frozen_loader._cached_pert_loaders = (n_img, noisy15_loader, occ_loader)
    else:
        _, noisy15_loader, occ_loader = cached_pert

    def _retention(clean_preds, pert_preds):
        mem_idx = [i for i, y in enumerate(labels) if clean_preds[i] == y]
        kept = sum(pert_preds[i] == labels[i] for i in mem_idx)
        return {
            "total_correct": sum(p == y for p, y in zip(pert_preds, labels)),
            "clean_memorized": len(mem_idx),
            "retained_on_memorized": kept,
            "retention_rate": round(kept / len(mem_idx), 5) if mem_idx else 0.0,
            "predictions": pert_preds,
        }

    try:
        if model.cfg.recurrent_forward_enabled:
            clean_on_preds = clean_comparison["on"]["predictions"]
            clean_ac_preds = clean_comparison["off"]["predictions"]
            nz_steps = clean_comparison["on"]["nonzero_recurrent_steps"]
            n15_on = frozen_evaluate(model, noisy15_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            occ_on = frozen_evaluate(model, occ_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]

            model.cfg.recurrent_forward_enabled = False
            n15_ac = frozen_evaluate(model, noisy15_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            occ_ac = frozen_evaluate(model, occ_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            model.cfg.recurrent_forward_enabled = True

            model.cfg.max_recurrent_hops = 1
            hop1_preds = frozen_evaluate(model, frozen_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            model.cfg.max_recurrent_hops = 2
            hop2_preds = frozen_evaluate(model, frozen_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            model.cfg.max_recurrent_hops = 0

            hop2_ablation = contrast(hop1_preds, clean_on_preds, labels)
            hop3_ablation = contrast(hop2_preds, clean_on_preds, labels)
            return {
                "epoch": epoch,
                "samples": n_img,
                "arm": "on",
                "tensor_sha256": tensor_hash,
                "hop_depth_counts": {
                    "hop_ge1": sum(s >= 1 for s in nz_steps),
                    "hop_ge2": sum(s >= 2 for s in nz_steps),
                    "hop_ge3": sum(s >= 3 for s in nz_steps),
                },
                "hop2_causal_contribution": hop2_ablation,
                "hop3_causal_contribution": hop3_ablation,
                "noise15": {
                    "on": _retention(clean_on_preds, n15_on),
                    "acute_off": _retention(clean_ac_preds, n15_ac),
                },
                "occ8x8": {
                    "on": _retention(clean_on_preds, occ_on),
                    "acute_off": _retention(clean_ac_preds, occ_ac),
                },
            }
        else:
            clean_off_preds = clean_comparison["native"]["predictions"]
            n15_off = frozen_evaluate(model, noisy15_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            occ_off = frozen_evaluate(model, occ_loader, predictions=True, known_tensor_hash=tensor_hash)["predictions"]
            return {
                "epoch": epoch,
                "samples": n_img,
                "arm": "off",
                "tensor_sha256": tensor_hash,
                "noise15": {"off": _retention(clean_off_preds, n15_off)},
                "occ8x8": {"off": _retention(clean_off_preds, occ_off)},
            }
    finally:
        model.cfg.recurrent_forward_enabled = rec_enabled_before
        model.cfg.max_recurrent_hops = max_hops_before
        model.train(mode_before)


def run(args):
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = copy.deepcopy(args.spec)
    runtime = dict(frozen_batch_size=1, test_every_epochs=1,
                   test_on_full_fit=False, stop_on_full_fit=True,
                   progress_interval_samples=250, stop_on_silence=True)
    runtime.update(spec.get('runtime', {}))
    for key in ('frozen_batch_size', 'progress_interval_samples'):
        if type(runtime[key]) is not int or runtime[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if type(runtime['test_every_epochs']) is not int or runtime['test_every_epochs'] < 0:
        raise ValueError('test_every_epochs must be a nonnegative integer')
    for key in ('test_on_full_fit', 'stop_on_full_fit', 'stop_on_silence'):
        if type(runtime[key]) is not bool:
            raise ValueError(f'{key} must be boolean')
    artifacts = ('protocol.json', 'history.json', 'result.json', 'resume.pt',
                 'best_model.pt', 'best_train_predictions.json')
    if not args.resume and any((out / name).exists() for name in artifacts):
        raise ValueError('Training records already exist; use a new directory or --resume')

    configure(args.threads)
    cfg = configuration(spec, spec['seed'], args.threads, args.data_root)
    initial_config = copy.deepcopy(asdict(cfg))
    schedule = copy.deepcopy(spec.get('epoch_parameters', []))
    limit = min(cfg.epochs, args.max_epochs or cfg.epochs)
    if type(limit) is not int or limit <= 0:
        raise ValueError('Training epoch limit must be a positive integer')
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    train, frozen, test, data_identity = loaders(
        cfg, spec.get('test_batch_size', 64), runtime['frozen_batch_size'])
    verify_dataset_hashes(cfg, dataset_hashes(data_identity))
    train_samples = len(train.dataset)
    if train_samples <= 0 or len(frozen.dataset) != train_samples:
        raise ValueError('Frozen evaluation must cover the nonempty training dataset')
    basis = f'completed_epoch_frozen_train{train_samples}'
    identity = code_identity()
    history, best, start = [], dict(correct=-1, epoch=0), 0
    result_path = out / 'result.json'
    saved, previous_result, best_artifacts = None, None, None

    # File locations and display choices do not alter the training contract.
    location_or_display = {
        'data_root', 'run_root', 'history_path', 'history_save_path',
        'live_plot', 'save_plots', 'plot_every_epoch', 'plot_refresh_seconds',
        'plot_save_seconds', 'plot_backend',
    }

    def training_config(value):
        return {key: item for key, item in value.items() if key not in location_or_display}

    def training_spec(value):
        value = copy.deepcopy(value)
        value['overrides'] = training_config(value.get('overrides', {}))
        return value

    if args.resume:
        saved = torch.load(out / 'resume.pt', map_location='cpu', weights_only=False)
        if saved.get('format') != FORMAT or training_spec(saved['spec']) != training_spec(spec):
            raise ValueError('Checkpoint format or training/runtime specification changed')
        start = saved['epoch']
        if type(start) is not int or start < 0:
            raise ValueError('Checkpoint has an invalid completed epoch')
        apply_epoch_parameters(cfg, initial_config, schedule, start)
        if training_config(saved['config']) != training_config(asdict(cfg)):
            raise ValueError('Training configuration changed on resume')
        if saved['data_identity'] != data_identity:
            raise ValueError('Data or split changed on resume')
        if saved['code_identity'] != identity:
            raise ValueError('Code changed on resume')
        history, best = copy.deepcopy(saved['history']), copy.deepcopy(saved['best'])
        if [row['epoch'] for row in history] != list(range(1, start + 1)):
            raise ValueError('Checkpoint history is not a complete epoch sequence')
        if any(row['online']['samples'] != train_samples or
               row['train']['samples'] != train_samples for row in history):
            raise ValueError('Checkpoint sample counts do not match the loaded training set')
        history_path = out / 'history.json'
        disk_history = read_history(out)
        if disk_history != history and disk_history != history[:-1]:
            raise ValueError('Saved history differs from the checkpoint; existing records were not changed')
        protocol_path = out / 'protocol.json'
        if not protocol_path.is_file():
            raise ValueError('Resume requires the original protocol')
        original_protocol = json.loads(protocol_path.read_text(encoding='utf-8'))
        if (training_spec(original_protocol['spec']) != training_spec(spec) or
                training_config(original_protocol['initial_resolved_config']) !=
                training_config(initial_config) or
                original_protocol['data_identity'] != data_identity or
                original_protocol['code_identity'] != identity):
            raise ValueError('Original protocol is incompatible with this resume request')
        if result_path.is_file():
            previous_result = json.loads(result_path.read_text(encoding='utf-8'))
            if previous_result.get('epoch') not in (start - 1, start):
                raise ValueError('Result and checkpoint epochs differ; existing records were not changed')
        if history:
            expected_correct = max(row['train']['correct'] for row in history)
            expected_epoch = next(row['epoch'] for row in history
                                  if row['train']['correct'] == expected_correct)
            if best['correct'] != expected_correct or best['epoch'] != expected_epoch:
                raise ValueError('Checkpoint best-record metadata disagrees with history')
            if not all((out / name).is_file()
                       for name in ('best_model.pt', 'best_train_predictions.json')):
                raise ValueError('Resume requires the saved best checkpoint and predictions')
            best_artifacts = history[-1].get('best_checkpoint')
            if (not best_artifacts or best_artifacts.get('epoch') != best['epoch'] or
                    best_artifacts.get('correct') != best['correct'] or
                    best_artifacts.get('checkpoint_sha256') != file_hash(out / 'best_model.pt') or
                    best_artifacts.get('prediction_file_sha256') !=
                    file_hash(out / 'best_train_predictions.json')):
                raise ValueError('Best artifacts differ from committed history; existing records were not changed')

    first_full_fit_epoch = next((row['epoch'] for row in history
                                if row['train']['samples'] > 0 and
                                row['train']['correct'] == row['train']['samples']), None)
    first_fit_evidence = None
    best_test = dict(correct=-1, epoch=0, acc=None, train_correct=None, train_acc=None)
    best_test_artifacts = None
    if history:
        tested = [row for row in history if row.get('test') is not None]
        if tested:
            peak = max(tested, key=lambda row: row['test']['correct'])
            best_test = dict(correct=peak['test']['correct'], epoch=peak['epoch'],
                             acc=peak['test']['acc'], train_correct=peak['train']['correct'],
                             train_acc=peak['train']['acc'])
            best_test_artifacts = history[-1].get('best_test_checkpoint')
            if (not best_test_artifacts or best_test_artifacts['epoch'] != best_test['epoch']
                    or not (out / 'best_test_model.pt').is_file()
                    or best_test_artifacts['checkpoint_sha256'] != file_hash(out / 'best_test_model.pt')):
                raise ValueError('Best test checkpoint differs from committed history')

    def full_fit_evidence(observation, epoch):
        return dict(acceptance_basis=basis, first_full_fit_epoch=epoch,
                    checkpoint_epoch=best['epoch'],
                    samples=observation['samples'], correct=observation['correct'],
                    frozen=observation['frozen'], backend=observation['backend'],
                    batch_size=observation['batch_size'],
                    tensor_sha256=observation['tensor_sha256'],
                    checkpoint_sha256=best_artifacts['checkpoint_sha256'],
                    prediction_file_sha256=best_artifacts['prediction_file_sha256'],
                    independent_verification_performed=False,
                    initialization_verification_performed=True)

    if first_full_fit_epoch is not None:
        if best['epoch'] != first_full_fit_epoch:
            raise ValueError('The best checkpoint does not identify the first full-fit epoch')
        first_fit_evidence = full_fit_evidence(history[first_full_fit_epoch - 1]['train'],
                                               first_full_fit_epoch)
        old_evidence = (previous_result or {}).get('success_evidence')
        if old_evidence:
            for key in ('first_full_fit_epoch', 'tensor_sha256', 'checkpoint_sha256',
                        'prediction_file_sha256'):
                if old_evidence.get(key) != first_fit_evidence[key]:
                    raise ValueError('Saved first-full-fit evidence is inconsistent')

    controller_best, plateau_epochs = -1.0, 0
    pending_controller = False
    if cfg.adaptive_sparsity_by_train_acc and history:
        controller = history[-1].get('sparsity_controller')
        if not controller:
            raise ValueError('Adaptive-sparsity resume requires the saved controller state')
        controller_best = controller['best_train_acc']
        plateau_epochs = controller['plateau_epochs']
        pending_controller = controller.get('pending_for_resume', False)
    # Validate metadata first, then restore model/RNG before changing any artifacts.
    model = HeterogeneousSNN(cfg, spec['lr_policy'])
    verify_initial_model(model)
    model.output_update_counters = dict.fromkeys(OUTPUT_UPDATE_COUNTER_KEYS, 0)
    assert not any(parameter.requires_grad for parameter in model.parameters())
    if saved is not None:
        model.load_state_dict(saved['model'])
        restore_rng(saved['rng'], train)
        model.output_update_counters.update(committed_output_update_counts(history))
    if args.resume:
        if disk_history != history:
            write_json(history_path, history)
        if start in (1, 5, 10, 20) and not (out / f"epoch_{start:03d}_model.pt").is_file():
            pin_epoch(out / "resume.pt", out, start)
    test_evaluator = OfficialTestEvaluator(cfg.data_root, spec.get('eval_processes', 3))
    checkpoint_policy = dict(resume_every_completed_epoch=True,
                             best_on_strict_frozen_train_improvement=True,
                             best_test_on_strict_official_test_improvement=True,
                             best_test_filename='best_test_model.pt',
                             fixed_epoch_snapshots=[1,5,10,20],
                             qualification='first frozen train1000 full fit at epoch <=20',
                             ranking='qualified runs by best official test correct in E1-100')
    if not args.resume:
        write_json(out / 'protocol.json', dict(
            format=FORMAT, spec=spec, config=initial_config,
            initial_resolved_config=initial_config, epoch_parameters=schedule,
            epoch_parameter_semantics='forbidden_all_learning_rates_fixed',
            fixed_neuron_learning_rates=model.fixed_neuron_learning_rate_record(),
            supervised_target_correction=dict(
                correct_class_boost_on_error=cfg.correct_class_boost_on_error,
                rule='supervised target-row correction at wrong-decision eligibility',
                output_rates='actual winner spike rates', wrong_target_actual_rate=0,
                target_oja_damping='no synthetic target rate or damping'),
            output_update_accounting=dict(
                counters=list(OUTPUT_UPDATE_COUNTER_KEYS),
                counted_after='successful output weight copy_',
                result_scope='sum of committed epoch output_update_counts'),
            resumed_from_epoch=0, data_identity=data_identity, code_identity=identity,
            initial_or_resumed_model_sha256=tensor_state_hash(model),
            initialization='seeded random', runtime=runtime,
            train_samples=train_samples, train_batch_size=train.batch_size,
            train_batches_per_epoch=len(train), train_frozen_samples=len(frozen.dataset),
            train_frozen_batch_size=frozen.batch_size, test_samples=len(test.dataset),
            test_batch_size=test.batch_size, split_seed=cfg.split_seed,
            official_test_every_epochs=runtime['test_every_epochs'],
            test_on_full_fit=runtime['test_on_full_fit'],
            test_on_full_fit_policy='first_completed_epoch_full_fit_only',
            checkpoint_policy=checkpoint_policy, lr_schedule=[],
            output_noise_std=cfg.output_noise_std,
            test_used_for_selection=True, pid=os.getpid(), acceptance_basis=basis,
            independent_verification_performed=False,
            initialization_verification_performed=True))
        save_checkpoint(out / 'resume.pt', model, cfg, spec, 0, history, best, train, data_identity)
    else:
        resume_event = dict(resumed_from_epoch=start, requested_epoch_limit=limit,
                            runtime=runtime, previous_result=previous_result,
                            code_identity=identity, resumed_model_sha256=tensor_state_hash(model),
                            original_protocol_preserved=True, history_prefix_preserved=True)
        if pending_controller and not stop_file_exists(out):
            controller_best, plateau_epochs, action = maybe_compress_sparsity(
                model, cfg, history[-1]['train']['acc'], controller_best, plateau_epochs)
            resume_event['pending_sparsity_controller_applied'] = dict(
                source_epoch=start, best_train_acc=controller_best,
                plateau_epochs=plateau_epochs, action=action)
        write_json(out / f'resume_event_{start}_{time.time_ns()}_{os.getpid()}.json',
                   resume_event)

    stop_requested = False

    def stop_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    previous_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in previous_handlers:
        signal.signal(sig, stop_signal)

    def result(status, **extra):
        value = dict(
            format=FORMAT, status=status, id=spec['id'], seed=cfg.seed, pid=os.getpid(),
            epoch=history[-1]['epoch'] if history else 0,
            best_correct=best['correct'], best_epoch=best['epoch'],
            completed_training_samples=sum(row['online']['samples'] for row in history),
            cumulative_output_update_counts=committed_output_update_counts(history),
            train_samples=train_samples, train_batch_size=train.batch_size,
            train_frozen_batch_size=frozen.batch_size, test_samples=len(test.dataset),
            test_batch_size=test.batch_size, split_seed=cfg.split_seed,
            test_every_epochs=runtime['test_every_epochs'],
            test_on_full_fit=runtime['test_on_full_fit'],
            test_on_full_fit_policy='first_completed_epoch_full_fit_only',
            checkpoint_policy=checkpoint_policy, output_noise_std=cfg.output_noise_std,
            first_full_fit_epoch=first_full_fit_epoch, success_evidence=first_fit_evidence,
            qualified=first_full_fit_epoch is not None and first_full_fit_epoch <= 20,
            qualification_status=('qualified' if first_full_fit_epoch is not None and first_full_fit_epoch <=20
                                  else 'ineligible' if history and history[-1]['epoch'] >=20 else 'pending'),
            best_test=copy.deepcopy(best_test), best_test_checkpoint=copy.deepcopy(best_test_artifacts),
            test_used_for_selection=True,
            updated_unix=time.time(), acceptance_basis=basis,
            independent_verification_performed=False, initialization_verification_performed=True)
        value.update(extra)
        return value

    def latest_metrics():
        tested = next((row for row in reversed(history) if row.get('test') is not None), None)
        return dict(
            latest_train_acc=history[-1]['train']['acc'] if history else None,
            latest_test_epoch=tested['epoch'] if tested else None,
            latest_test_correct=tested['test']['correct'] if tested else None,
            latest_test_acc=tested['test']['acc'] if tested else None)

    try:
        write_json(result_path, result('running', **latest_metrics()))
        for epoch in range(start + 1, limit + 1):
            if stop_requested or stop_file_exists(out):
                break
            phase_start = apply_epoch_parameters(cfg, initial_config, schedule, epoch)
            tick = time.monotonic()
            model.reset_hebb_monitor()
            epoch_sparsities = list(model.current_k_wta_sparsities)
            epoch_k = [kwta_count(width, sparsity, cfg.kwta_count_mode)
                       for width, sparsity in zip(cfg.hidden_dims, epoch_sparsities)]
            last_progress = 0
            training_batches = 0

            def progress(step, total, meter):
                nonlocal last_progress, training_batches
                training_batches = step
                crossed = (meter.total // runtime['progress_interval_samples'] >
                           last_progress // runtime['progress_interval_samples'])
                if crossed or meter.total == train_samples:
                    write_json(out / 'progress.json', dict(
                        epoch=epoch, step=meter.total, total=train_samples,
                        processed_samples=meter.total, processed_batches=step,
                        online_correct=meter.correct, phase='training', updated_unix=time.time()))
                    last_progress = meter.total

            before = output_update_counts(model)
            online = compact_metrics(run_epoch(model, train, cfg.device, True, epoch - 1, progress))
            after = output_update_counts(model)
            epoch_counts = {key: after[key] - before[key] for key in OUTPUT_UPDATE_COUNTER_KEYS}
            with observe_frozen(model, data_identity) as traces:
                observation = frozen_evaluate(model, frozen, predictions=True)
            if online['samples'] != train_samples or observation['samples'] != train_samples:
                raise ValueError('A completed epoch must train and evaluate the full selected dataset')
            full_fit = observation['samples'] > 0 and observation['correct'] == observation['samples']
            new_full_fit = full_fit and first_full_fit_epoch is None
            periodic_test = (runtime['test_every_epochs'] > 0 and
                             (epoch % runtime['test_every_epochs'] == 0 or epoch in (1, limit)))
            due = periodic_test or (runtime['test_on_full_fit'] and new_full_fit)
            test_result = None
            if due:
                test_result = test_evaluator.evaluate(model, test)
            if cfg.recurrent_forward_enabled:
                comparison = compare_on_frozen(
                    model, frozen, traces, epoch, data_identity, known_tensor_hash=observation["tensor_sha256"])
                native_result = comparison["on"]
            else:
                comparison = pack_native(traces, epoch, data_identity, observation)
                native_result = comparison["native"]
            if (native_result["predictions"] != observation["predictions"]
                    or native_result["correct"] != observation["correct"]
                    or comparison["tensor_sha256"] != observation["tensor_sha256"]):
                raise AssertionError("Diagnostic differs from the committed native freeze")
            trace_path = Path("counterfactual") / f"epoch_{epoch:03d}.json"
            trace_sha256 = write_json(out / trace_path, comparison, compact=True)
            if epoch in (1, 30, limit) or (full_fit and runtime['stop_on_full_fit']):
                probe_data = run_capacity_probes(model, frozen, comparison, data_identity, epoch)
                write_json(out / "capacity_probes" / f"epoch_{epoch:03d}.json", probe_data, compact=True)
            row = dict(
                counterfactual=dict(path=trace_path.as_posix(), sha256=trace_sha256),
                epoch=epoch, online=online, training_batches=training_batches,
                train_batch_size=train.batch_size, output_update_counts=epoch_counts,
                cumulative_output_update_counts=after,
                train={key: value for key, value in observation.items()
                       if key not in ('predictions', 'labels')},
                test=test_result, seconds=time.monotonic() - tick,
                test_trigger=(['periodic'] if periodic_test else []) +
                             (['first_full_fit'] if runtime['test_on_full_fit'] and new_full_fit else []),
                effective_lrs=model.learning_rates(epoch - 1),
                effective_recurrent_lr=model.recurrent_learning_rate(epoch - 1),
                parameter_phase_start_epoch=phase_start, output_noise_std=cfg.output_noise_std,
                k_wta_sparsities=epoch_sparsities, k_wta_counts=epoch_k)
            if cfg.monitor_hebb_balance:
                row['hebb_monitor'] = model.get_hebb_monitor_summary()
            improved = observation['correct'] > best['correct']
            if improved:
                best = dict(correct=observation['correct'], epoch=epoch)
            history.append(row)
            if improved:
                save_checkpoint(out / 'best_model.pt', model, cfg, spec, epoch,
                                history, best, train, data_identity)
                write_json(out / 'best_train_predictions.json', dict(
                    epoch=epoch, predictions=observation['predictions'],
                    labels=observation['labels'], indices=data_identity['indices']))
                best_artifacts = dict(
                    epoch=epoch, correct=observation['correct'],
                    tensor_sha256=observation['tensor_sha256'],
                    checkpoint_sha256=file_hash(out / 'best_model.pt'),
                    prediction_file_sha256=file_hash(out / 'best_train_predictions.json'))
            row['best_checkpoint'] = copy.deepcopy(best_artifacts)
            if test_result is not None and test_result['correct'] > best_test['correct']:
                if test_result['tensor_sha256'] != observation['tensor_sha256']:
                    raise AssertionError('Frozen train and official test evaluated different weights')
                best_test = dict(correct=test_result['correct'], epoch=epoch, acc=test_result['acc'],
                                 train_correct=observation['correct'], train_acc=observation['acc'])
                save_checkpoint(out / 'best_test_model.pt', model, cfg, spec, epoch,
                                history, best, train, data_identity)
                if epoch == 1:
                    pin_epoch(out / 'best_test_model.pt', out, epoch)
                best_test_artifacts = dict(**best_test, tensor_sha256=observation['tensor_sha256'],
                                          checkpoint_sha256=file_hash(out / 'best_test_model.pt'))
                write_json(out / 'best_test_record.json', dict(**best_test_artifacts,
                           test_samples=test_result['samples'], train_samples=observation['samples'],
                           test_used_for_selection=True))
            row['best_test_checkpoint'] = copy.deepcopy(best_test_artifacts)
            if new_full_fit:
                first_full_fit_epoch = epoch
                first_fit_evidence = full_fit_evidence(observation, epoch)

            silence_stop = (runtime['stop_on_silence'] and
                            observation.get('decision_coverage') == 0)
            full_fit_stop = full_fit and runtime['stop_on_full_fit']
            continuing = (epoch < limit and not full_fit_stop and not silence_stop and
                          not stop_requested and not stop_file_exists(out))
            if cfg.adaptive_sparsity_by_train_acc:
                if continuing:
                    controller_best, plateau_epochs, action = maybe_compress_sparsity(
                        model, cfg, observation['acc'], controller_best, plateau_epochs)
                else:
                    action = 'not_applied_at_stop_boundary'
                row['sparsity_controller'] = dict(
                    best_train_acc=controller_best, plateau_epochs=plateau_epochs,
                    action=action, pending_for_resume=not continuing)
            if epoch in (1, 5, 10, 20, limit) or (epoch % 10 == 0) or (not continuing):
                save_checkpoint(out / 'resume.pt', model, cfg, spec, epoch,
                                history, best, train, data_identity)
                if epoch in (5, 10, 20):
                    pin_epoch(out / 'resume.pt', out, epoch)
            write_json(out / 'history.json', history)
            status = 'success' if full_fit_stop else ('stopped' if silence_stop else 'running')
            extra = latest_metrics()
            if silence_stop and not full_fit_stop:
                extra.update(
                    terminal_reason='user_configured_frozen_silence_stop',
                    evidence=dict(stop_on_silence=True,
                                  frozen_samples=observation['samples'],
                                  decision_coverage=observation['decision_coverage'],
                                  output_noise_std=cfg.output_noise_std,
                                  note='Stopped by the user-selected silence policy; no absorbing-state claim.'))
            write_json(result_path, result(status, **extra))
            test_score = (f"{test_result['correct']}/{test_result['samples']} ({test_result['acc']:.2f}%)"
                          if test_result is not None else "未评估")
            print(f"{spec['id']} seed={cfg.seed} epoch={epoch} "
                  f"train={observation['correct']}/{observation['samples']} "
                  f"best={best['correct']} test={test_score} "
                  f"sec={row['seconds']:.1f}", flush=True)
            if full_fit_stop or silence_stop:
                return
        finished_epoch = history[-1]['epoch'] if history else 0
        status = 'complete' if finished_epoch >= cfg.epochs else 'stopped'
        reason = ('configured_epoch_budget' if status == 'complete' else
                  'requested_epoch_limit' if finished_epoch >= limit else 'user_stop')
        write_json(result_path, result(status, terminal_reason=reason, **latest_metrics()))
    except Exception:
        write_json(result_path, result('failed', error=traceback.format_exc(), **latest_metrics()))
        raise
    finally:
        test_evaluator.close()
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def read_history(out):
    path = out / "history.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def dataset_hashes(identity):
    return {
        "indices_sha256": indices_sha256(identity["indices"]),
        "labels_sha256": indices_sha256(identity["labels"]),
        "train_pixels_sha256": identity["train_pixels_sha256"],
        "test_pixels_sha256": identity["test_pixels_sha256"],
        "test_labels_sha256": identity["test_labels_sha256"],
    }


def verify_dataset_hashes(cfg, hashes):
    if (hashes["test_pixels_sha256"] != REFERENCE_DATA_1000["test_pixels_sha256"]
            or hashes["test_labels_sha256"] != REFERENCE_DATA_1000["test_labels_sha256"]):
        raise RuntimeError("官方 MNIST 测试集像素或标签与归档不符")
    if cfg.train_size == 1000 and cfg.split_seed == 2026 and hashes != REFERENCE_DATA_1000:
        raise RuntimeError("train_size=1000 数据像素、标签或切分与归档不符")


def expected_initial_hashes(cfg, lr_policy):
    if cfg.port_split_frac == 0.0:
        if cfg.hidden_dims == [500]:
            return REFERENCE_E0, REFERENCE_MULTIPLIERS
        if cfg.hidden_dims == [1000]:
            return REFERENCE_E0_1000, REFERENCE_MULTIPLIERS_1000
        if cfg.hidden_dims == [750]:
            return REFERENCE_E0_750, REFERENCE_MULTIPLIERS_750
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        ref_model = HeterogeneousSNN(copy.deepcopy(cfg), lr_policy)
        return (
            tensor_state_hash(ref_model),
            ref_model.fixed_neuron_learning_rate_record()["b_sha256"],
        )


def verify_initial_model(model):
    tensor_hash = tensor_state_hash(model)
    multiplier_hash = model.fixed_neuron_learning_rate_record()["b_sha256"]
    expected_e0, expected_b = expected_initial_hashes(model.cfg, model.lr_policy)
    if tensor_hash != expected_e0 or multiplier_hash != expected_b:
        raise RuntimeError(f"随机初始权重或神经元倍率未能复现。E0 SHA256 为 {tensor_hash}，倍率 SHA256 为 {multiplier_hash}")


TUNABLE_OPTION_KEYS = (
    "hidden_size", "refractory_steps", "output_threshold", "input_lr", "feedback_lr", "output_lr",
    "rec_oja_idle_gamma", "hidden_adapt_jump", "out_syn_beta",
    "out_lateral_inh", "rec_apical_gain", "rec_lateral_inh", "rpe_rival_tau",
    "rec_ne_boost", "out_rival_ltd", "in_err_ach", "out_d2_surround", "rec_apical_sat",
    "rec_surprise_boost", "rec_homeo_floor", "out_urgency_hold",
    "input_oja_beta", "rec_oja_beta",
    "ff_std_drop", "ff_std_floor", "rec_sqrt_k_scale",
    "rec_err_apical", "rec_err_recruit", "rec_signed_limit",
    "out_spike_target", "port_split_frac", "port_rec_thr_scale",
    "out_conflict_margin", "rpe_min_floor", "post_onset_hops", "in_winner_spec",
)


def make_spec(args, enabled):
    base_defaults = {
        "hidden_size": 500,
        "rec_oja_idle_gamma": 1.0,
        "hidden_adapt_jump": 0.0,
        "hidden_adapt_decay": 0.8,
        "out_syn_beta": 0.0,
        "out_lateral_inh": 0.0,
        "rec_apical_gain": 0.0,
        "rec_lateral_inh": 0.0,
        "rpe_rival_tau": 0.0,
        "rec_ne_boost": 0.0,
        "out_rival_ltd": 0.0,
        "in_err_ach": 0.0,
        "out_d2_surround": 0.0,
        "rec_apical_sat": 0.0,
        "rec_surprise_boost": 0.0,
        "rec_homeo_floor": 0.0,
        "out_urgency_hold": 0.0,
        "input_oja_beta": float(MODEL_PARAMS["oja_betas"][0]),
        "rec_oja_beta": float(MODEL_PARAMS["recurrent_oja_beta"]),
        "ff_std_drop": 0.0,
        "ff_std_floor": 0.25,
        "rec_sqrt_k_scale": 0.0,
        "rec_err_apical": 0.0,
        "rec_err_recruit": 0.5,
        "rec_signed_limit": 0.0,
        "out_spike_target": 1,
        "port_split_frac": 0.0,
        "port_rec_thr_scale": 0.45,
        "out_conflict_margin": 0.0,
        "rpe_min_floor": 0.10,
        "post_onset_hops": 0,
        "in_winner_spec": 0.0,
    }
    options = {**base_defaults, **dict(PRESETS[args.preset])}
    name = args.preset
    for key in TUNABLE_OPTION_KEYS:
        requested = getattr(args, key, None)
        if requested is not None:
            options[key] = requested
            name = f"{name}_{key}_{requested}"
    hidden_size = int(options["hidden_size"])
    if isinstance(options["hidden_size"], bool) or not 1 <= hidden_size <= 1000:
        raise ValueError("hidden_size must be an integer in [1, 1000]")
    train_size = int(args.train_size) if getattr(args, "train_size", None) is not None else int(MODEL_PARAMS["train_size"])
    threads = int(getattr(args, "threads", 1) or 1)
    test_every = int(getattr(args, "test_every_epochs", 10))
    model = copy.deepcopy(MODEL_PARAMS)
    model.update(train_size=train_size,
                 cpu_threads=threads,
                 hidden_dims=[hidden_size],
                 hidden_refractory_steps=int(options["refractory_steps"]),
                 lif_thresholds=[0.6, float(options["output_threshold"])],
                 lrs=[float(options["input_lr"]), float(options["output_lr"])],
                 recurrent_lr=float(options["feedback_lr"]),
                 oja_betas=[float(options["input_oja_beta"]), float(MODEL_PARAMS["oja_betas"][1])],
                 recurrent_oja_beta=float(options["rec_oja_beta"]),
                 rec_oja_idle_gamma=float(options["rec_oja_idle_gamma"]),
                 hidden_adapt_jump=float(options["hidden_adapt_jump"]),
                 hidden_adapt_decay=float(options["hidden_adapt_decay"]),
                 out_syn_beta=float(options["out_syn_beta"]),
                 out_lateral_inh=float(options["out_lateral_inh"]),
                 rec_apical_gain=float(options["rec_apical_gain"]),
                 rec_lateral_inh=float(options["rec_lateral_inh"]),
                 rpe_rival_tau=float(options["rpe_rival_tau"]),
                 rec_ne_boost=float(options["rec_ne_boost"]),
                 out_rival_ltd=float(options["out_rival_ltd"]),
                 in_err_ach=float(options["in_err_ach"]),
                 out_d2_surround=float(options["out_d2_surround"]),
                 rec_apical_sat=float(options["rec_apical_sat"]),
                 rec_surprise_boost=float(options["rec_surprise_boost"]),
                 rec_homeo_floor=float(options["rec_homeo_floor"]),
                 out_urgency_hold=float(options["out_urgency_hold"]),
                 ff_std_drop=float(options["ff_std_drop"]),
                 ff_std_floor=float(options["ff_std_floor"]),
                 rec_sqrt_k_scale=float(options["rec_sqrt_k_scale"]),
                 rec_err_apical=float(options["rec_err_apical"]),
                 rec_err_recruit=float(options["rec_err_recruit"]),
                 rec_signed_limit=float(options["rec_signed_limit"]),
                 out_spike_target=int(options["out_spike_target"]),
                 port_split_frac=float(options["port_split_frac"]),
                 port_rec_thr_scale=float(options["port_rec_thr_scale"]),
                 out_conflict_margin=float(options["out_conflict_margin"]),
                 rpe_min_floor=float(options["rpe_min_floor"]),
                 post_onset_hops=int(options["post_onset_hops"]),
                 in_winner_spec=float(options["in_winner_spec"]),
                 recurrent_forward_enabled=enabled,
                 data_root=str(args.data_root), run_root=str(args.output_dir or "."),
                 device="cpu", input_dim=784, num_classes=10, lr_decay_every=0,
                 evaluate_test=True, live_plot=False, save_plots=False)
    implementation = "on" if enabled else "off"
    return dict(id=f"{name}_{implementation}", overrides=model,
                lr_policy=copy.deepcopy(LR_POLICY), seed=3407, epochs=100, epoch_parameters=[],
                test_batch_size=64, eval_processes=0, runtime=dict(
                    frozen_batch_size=64, test_every_epochs=test_every, test_on_full_fit=False,
                    stop_on_full_fit=False, stop_on_silence=False, progress_interval_samples=3000))


def check_only(args):
    """Check actual data, initial states, fixed shuffle, three frozen paths, and Phase 2 probes without learning."""
    threads = int(getattr(args, "threads", 1) or 1)
    configure(threads)
    observations = {}
    probes_out = {}
    pair_identity = None
    for enabled in (True, False):
        spec = make_spec(args, enabled)
        cfg = configuration(spec, 3407, threads, args.data_root)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        train, frozen, test, identity = loaders(cfg, test_batch_size=64, frozen_batch_size=64)
        hashes = dataset_hashes(identity)
        verify_dataset_hashes(cfg, hashes)
        model = HeterogeneousSNN(cfg, spec["lr_policy"])
        verify_initial_model(model)
        shuffle = list(iter(train.sampler))
        this_identity = (hashes, shuffle, tensor_state_hash(model))
        if pair_identity is not None and this_identity != pair_identity:
            raise AssertionError("配对初值、样本身份或打乱顺序不一致")
        pair_identity = this_identity
        n = 32
        probe_ds = TensorDataset(frozen.dataset.tensors[0][:n], frozen.dataset.tensors[1][:n])
        probe = DataLoader(probe_ds, batch_size=16, shuffle=False,
                           generator=torch.Generator().manual_seed(123456))
        subset = {key: identity[key][:n] for key in ("indices", "labels")}
        with observe_frozen(model, subset) as trace:
            metric = frozen_evaluate(model, probe, predictions=True)
        if enabled:
            item = compare_on_frozen(model, probe, trace, 0, subset)
            observations["on"], observations["acute_off"] = item["on"], item["off"]
            probes_out["on"] = run_capacity_probes(model, probe, item, subset, 0)
        else:
            packed = pack_native(trace, 0, subset, metric)
            observations["off"] = packed["native"]
            probes_out["off"] = run_capacity_probes(model, probe, packed, subset, 0)
    if observations["acute_off"] != observations["off"]:
        raise AssertionError("E0 同权重临时关闭与独立全程关闭读出不一致")
    if probes_out["on"]["noise15"]["acute_off"]["predictions"] != probes_out["off"]["noise15"]["off"]["predictions"]:
        raise AssertionError("E0 加噪吸引盆读出 acute_OFF 与 OFF 不一致")
    expected_e0, expected_b = expected_initial_hashes(cfg, spec["lr_policy"])
    print(json.dumps(dict(preset=args.preset, hidden_size=cfg.hidden_dims[0],
                          kwta_k=kwta_count(cfg.hidden_dims[0], cfg.k_wta_sparsities[0], cfg.kwta_count_mode),
                          train_samples=len(frozen.dataset), test_samples=len(test.dataset),
                          load_ratio_P_over_H=round(len(frozen.dataset) / cfg.hidden_dims[0], 3),
                          epochs_trained=0, e0_sha256=expected_e0,
                          b_sha256=expected_b, dataset=hashes,
                          frozen_probe_samples=n, same_shuffle=True,
                          correct={key: row["correct"] for key, row in observations.items()},
                          feedback_step_events={key: row["feedback_step_events"] for key, row in observations.items()},
                          hop_depth_E0=probes_out["on"]["hop_depth_counts"],
                          noise15_probe_correct={
                              "on": probes_out["on"]["noise15"]["on"]["total_correct"],
                              "acute_off": probes_out["on"]["noise15"]["acute_off"]["total_correct"],
                              "off": probes_out["off"]["noise15"]["off"]["total_correct"],
                          }),
                     ensure_ascii=False, indent=2))


def train_arm(args):
    """A separate process, RNG and native checkpoint for each arm."""
    arm = args._arm
    out = args.output_dir / arm
    out.mkdir(exist_ok=True)
    threads = int(getattr(args, "threads", 1) or 1)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    spec = make_spec(args, arm == "on")
    with _training_lock(out / ".worker.lock"):
        if stop_file_exists(out):
            return
        checkpoint = out / "resume.pt"
        resume = args.resume and checkpoint.is_file()
        if not resume and any(p.name != ".worker.lock" for p in out.iterdir()):
            raise ValueError(f"{out} 已有记录且缺少可用续跑条件，请检查原目录")
        history = read_history(out)
        if resume and len(history) >= args.max_epochs:
            return
        local = argparse.Namespace(spec=spec, output_dir=out, resume=resume, threads=threads,
                                   data_root=str(args.data_root), max_epochs=args.max_epochs)
        run(local)



def _window_stats(on_vals, off_vals, full_score=None):
    assert len(on_vals) == len(off_vals)
    if not on_vals:
        return {"available": False}
    deltas = [a - b for a, b in zip(on_vals, off_vals)]
    wins = sum(d > 0 for d in deltas)
    losses = sum(d < 0 for d in deltas)
    ties = sum(d == 0 for d in deltas)
    mean_on = sum(on_vals) / len(on_vals)
    mean_off = sum(off_vals) / len(off_vals)
    mean_delta = mean_on - mean_off
    if len(deltas) > 1:
        max_idx = max(range(len(deltas)), key=lambda i: deltas[i])
        rem = [d for i, d in enumerate(deltas) if i != max_idx]
        trimmed_delta = sum(rem) / len(rem)
    else:
        trimmed_delta = mean_delta
    earlier_full = False
    if full_score is not None:
        on_f = next((i + 1 for i, v in enumerate(on_vals) if v >= full_score), None)
        off_f = next((i + 1 for i, v in enumerate(off_vals) if v >= full_score), None)
        if on_f is not None and (off_f is None or on_f < off_f):
            earlier_full = True
    win_pass = (wins >= 2 and wins > losses and trimmed_delta > 0.0) or earlier_full
    return {
        "available": True,
        "epochs": len(on_vals),
        "on_mean": round(mean_on, 4),
        "off_mean": round(mean_off, 4),
        "mean_delta": round(mean_delta, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "trimmed_mean_delta": round(trimmed_delta, 4),
        "window_pass": win_pass,
    }


def _summarize_probe_pair(out, epoch):
    p_on = out / "on" / "capacity_probes" / f"epoch_{epoch:03d}.json"
    p_off = out / "off" / "capacity_probes" / f"epoch_{epoch:03d}.json"
    if not (p_on.is_file() and p_off.is_file()):
        return None
    d_on = json.loads(p_on.read_text(encoding="utf-8"))
    d_off = json.loads(p_off.read_text(encoding="utf-8"))
    out_probe = {
        "epoch": epoch,
        "samples": d_on["samples"],
        "hop_depth_counts": d_on.get("hop_depth_counts"),
        "hop2_causal_contribution": d_on.get("hop2_causal_contribution"),
        "hop3_causal_contribution": d_on.get("hop3_causal_contribution"),
    }
    for pert in ("noise15", "occ8x8"):
        r_on = d_on[pert]["on"]
        r_ac = d_on[pert]["acute_off"]
        r_of = d_off[pert]["off"]
        out_probe[pert] = {
            "on_correct": r_on["total_correct"],
            "acute_off_correct": r_ac["total_correct"],
            "off_correct": r_of["total_correct"],
            "on_minus_off": r_on["total_correct"] - r_of["total_correct"],
            "on_minus_acute_off": r_on["total_correct"] - r_ac["total_correct"],
            "retention_rate_on": r_on["retention_rate"],
            "retention_rate_acute_off": r_ac["retention_rate"],
            "retention_rate_off": r_of["retention_rate"],
        }
    return out_probe


def _summarize_pair_windows(out, rows, common_epochs):
    proto_path = out / "on" / "protocol.json"
    proto = json.loads(proto_path.read_text(encoding="utf-8")) if proto_path.is_file() else {}
    labels = proto.get("data_identity", {}).get("labels", [])
    n_img = len(labels) or int(MODEL_PARAMS["train_size"])

    early_rows = [r for r in rows if 1 <= r["epoch"] <= 30]
    late_rows = [r for r in rows if 81 <= r["epoch"] <= 100]
    early_stats = _window_stats(
        [r["train_on"] for r in early_rows],
        [r["train_off"] for r in early_rows],
        full_score=n_img,
    )
    late_train_stats = _window_stats(
        [r["train_on"] for r in late_rows],
        [r["train_off"] for r in late_rows],
        full_score=n_img,
    )
    tested_rows = [r for r in rows if r.get("test_on") is not None and r.get("test_off") is not None]
    late_tested_rows = [r for r in late_rows if r.get("test_on") is not None and r.get("test_off") is not None]
    passive_test = {
        "used_for_selection": False,
        "evaluated_epochs": [r["epoch"] for r in tested_rows],
        "latest_test_on": tested_rows[-1]["test_on"] if tested_rows else None,
        "latest_test_off": tested_rows[-1]["test_off"] if tested_rows else None,
        "late_tested_mean_on": round(sum(r["test_on"] for r in late_tested_rows) / len(late_tested_rows), 2) if late_tested_rows else None,
        "late_tested_mean_off": round(sum(r["test_off"] for r in late_tested_rows) / len(late_tested_rows), 2) if late_tested_rows else None,
    }

    fb_by_ep = {}
    acute_by_ep = {}
    for ep in range(1, common_epochs + 1):
        cf_p = out / "on" / "counterfactual" / f"epoch_{ep:03d}.json"
        if cf_p.is_file():
            cf = json.loads(cf_p.read_text(encoding="utf-8"))
            s = cf["summary"]
            fb_by_ep[ep] = s["feedback_images"]
            acute_by_ep[ep] = (
                s["changed_predictions"],
                s["correct_only_when_on"],
                s["correct_only_when_off"],
                s["on_minus_off_correct"],
            )

    def _acute_window(lo, hi):
        eps = [e for e in range(lo, min(hi, common_epochs) + 1) if e in acute_by_ep]
        if not eps:
            return None
        return {
            "epochs": len(eps),
            "changed_sum": sum(acute_by_ep[e][0] for e in eps),
            "only_when_on_sum": sum(acute_by_ep[e][1] for e in eps),
            "only_when_off_sum": sum(acute_by_ep[e][2] for e in eps),
            "net_acute_gain_sum": sum(acute_by_ep[e][3] for e in eps),
            "net_acute_gain_mean": round(sum(acute_by_ep[e][3] for e in eps) / len(eps), 4),
        }

    stable20 = None
    if len(late_rows) == 20 and labels:
        s_on, s_ac, s_off = [True] * n_img, [True] * n_img, [True] * n_img
        for ep in range(81, 101):
            c_on = json.loads((out / "on" / "counterfactual" / f"epoch_{ep:03d}.json").read_text(encoding="utf-8"))
            c_off = json.loads((out / "off" / "counterfactual" / f"epoch_{ep:03d}.json").read_text(encoding="utf-8"))
            for i, y in enumerate(labels):
                s_on[i] = s_on[i] and (c_on["on"]["predictions"][i] == y)
                s_ac[i] = s_ac[i] and (c_on["off"]["predictions"][i] == y)
                s_off[i] = s_off[i] and (c_off["native"]["predictions"][i] == y)
        stable20 = {
            "on": sum(s_on),
            "acute_off": sum(s_ac),
            "off": sum(s_off),
            "on_minus_off": sum(s_on) - sum(s_off),
            "on_minus_acute_off": sum(s_on) - sum(s_ac),
        }

    probes = {}
    for p_ep in sorted({1, 30, common_epochs}):
        if p_ep >= 1:
            pr = _summarize_probe_pair(out, p_ep)
            if pr is not None:
                probes[f"E{p_ep}"] = pr

    e1_fb = fb_by_ep.get(1, 0)
    e30_fb = round(sum(fb_by_ep[e] for e in range(1, min(30, common_epochs) + 1) if e in fb_by_ep) / max(1, min(30, common_epochs)), 2) if common_epochs >= 1 else 0.0
    e81_fb = round(sum(fb_by_ep[e] for e in range(81, 101) if e in fb_by_ep) / 20.0, 2) if len(late_rows) == 20 else None

    early_off_acc = (100.0 * early_stats["off_mean"] / n_img) if early_stats.get("available") else 0.0
    off_healthy = bool(early_off_acc >= 70.0)
    peak_on = max((r["train_on"] for r in rows), default=0)
    peak_off = max((r["train_off"] for r in rows), default=0)

    return {
        "common_epochs": common_epochs,
        "train_samples": n_img,
        "off_health_guardrail": {
            "early_off_acc_pct": round(early_off_acc, 2),
            "healthy_non_silent": off_healthy,
        },
        "early_train_E1_30": early_stats,
        "late_train_E81_100": late_train_stats,
        "peak_train": {
            "on": peak_on,
            "off": peak_off,
            "on_minus_off": peak_on - peak_off,
            "first_95pct_on": next((r["epoch"] for r in rows if r["train_on"] >= math.ceil(0.95 * n_img)), None),
            "first_95pct_off": next((r["epoch"] for r in rows if r["train_off"] >= math.ceil(0.95 * n_img)), None),
            "first_98pct_on": next((r["epoch"] for r in rows if r["train_on"] >= math.ceil(0.98 * n_img)), None),
            "first_98pct_off": next((r["epoch"] for r in rows if r["train_off"] >= math.ceil(0.98 * n_img)), None),
            "first_99pct_on": next((r["epoch"] for r in rows if r["train_on"] >= math.ceil(0.99 * n_img)), None),
            "first_99pct_off": next((r["epoch"] for r in rows if r["train_off"] >= math.ceil(0.99 * n_img)), None),
        },
        "stable20_train_E81_100": stable20,
        "acute_recurrence_dependence": {
            "E1_30": _acute_window(1, 30),
            "E81_100": _acute_window(81, 100),
        },
        "recurrence_feedback_images": {"E1": e1_fb, "E1_30_mean": e30_fb, "E81_100_mean": e81_fb},
        "capacity_probes": probes,
        "passive_test_summary": passive_test,
        "capacity_dual_train_pass": bool(
            off_healthy
            and len(early_rows) == 30
            and len(late_rows) == 20
            and early_stats.get("window_pass")
            and late_train_stats.get("window_pass")
        ),
    }


def list_presets():
    bio_defaults = {
        "rec_oja_idle_gamma": 1.0, "hidden_adapt_jump": 0.0, "out_syn_beta": 0.0,
        "out_lateral_inh": 0.0, "rec_apical_gain": 0.0, "rec_lateral_inh": 0.0,
        "rpe_rival_tau": 0.0, "rec_ne_boost": 0.0, "out_rival_ltd": 0.0,
        "in_err_ach": 0.0, "out_d2_surround": 0.0, "rec_apical_sat": 0.0,
        "rec_surprise_boost": 0.0, "rec_homeo_floor": 0.0, "out_urgency_hold": 0.0,
        "ff_std_drop": 0.0, "rec_sqrt_k_scale": 0.0, "rec_err_apical": 0.0,
        "rec_signed_limit": 0.0, "out_spike_target": 1, "port_split_frac": 0.0,
        "out_conflict_margin": 0.0, "in_winner_spec": 0.0,
    }
    highlights = {
        "c1782": "Default P=10k 5-Bio-Feature Matched Champion (H=500: 99.41%/peak 99.62%, Test peak 93.36%; H=1000: 99.92%/peak 100.00%)",
        "c1778": "P=10k 5-Bio-Feature Matched Co-Champion (H=500: 99.23%/peak 99.51%; H=1000: 99.91%/peak 99.99%)",
        "c1825": "Full-MNIST P=60k 5-Bio-Feature Matched Champion (H=500: 96.02%/Test peak 95.36%; H=1000: 98.22%/peak 98.43%, GapExp +83.7%, Test peak 95.89%)",
        "c1821": "Full-MNIST P=60k 5-Bio-Feature High-Test Co-Champion (H=500: Test 95.17%; H=1000: Train 97.64%, Test 95.72%)",
        "c1807": "P=30k 5-Bio-Feature Mid-Scale Champion (H=500: 97.06%, Test 95.11%)",
        "c1794": "P=20k 5-Bio-Feature Mid-Scale Champion (H=500: 97.92%, GapExp +77.91%)",
        "c1548": "7-Bio-Feature H=500 Capacity Peak (H=500: 99.60%/peak 99.73%; H=1000: 99.91%)",
        "c1709": "8-Bio-Feature Ablation Champion (H=500: 99.55%; H=1000: 99.95%/peak 100.00%)",
        "c1822": "8-Bio-Feature Full-MNIST Stability Champion (H=500: St20 52,486; H=1000: St20 54,214)",
        "c1107": "H=1000 5-Bio-Feature P=10k Anchor (PeakON=100.00%, GapExp=+99.56%)",
        "c1410": "H=1000 10->5 Ablated 5-Bio-Feature Anchor (GapExp=+99.68%, Stable20=9953)",
        "c1211": "H=1000 8-Bio-Feature Ceiling Anchor (P=10k 99.992%; P=60k Train 95.7%)",
    }
    print(f"Built-in Presets Overview (Default --preset {DEFAULT_PRESET}):")
    print("-" * 116)
    print(f"{'Preset':<10} | {'H(k)':<8} | {'Bio#':<4} | {'Summary / Active Bio-Inspired Features'}")
    print("-" * 116)
    for pid, p in PRESETS.items():
        h = int(p.get("hidden_size", 500))
        k = int(math.floor(0.0390625 * h))
        hk = f"{h}({k})"
        active = [
            fk for fk, dv in bio_defaults.items()
            if (int(p.get(fk, dv)) != dv if fk == "out_spike_target" else abs(float(p.get(fk, dv)) - float(dv)) > 1e-11)
        ]
        desc = highlights.get(pid, f"Active features: {', '.join(active) if active else 'base Oja + Top-k'}")
        print(f"{pid:<10} | {hk:<8} | {len(active):<4} | {desc}")

def consolidate(out):
    """Align epochs by their numbers and compare independent and acute predictions on the same images."""
    histories = {arm: read_history(out / arm) for arm in ("on", "off")}
    common_epochs = min(map(len, histories.values()))
    rows = []
    if common_epochs:
        protocols = {arm: json.loads((out / arm / "protocol.json").read_text(encoding="utf-8"))
                     for arm in histories}
        identity = protocols["on"]["data_identity"]
        manifest_path = out / "pair_protocol.json"
        expected_e0 = (
            json.loads(manifest_path.read_text(encoding="utf-8")).get("expected_e0_sha256", REFERENCE_E0)
            if manifest_path.is_file()
            else REFERENCE_E0
        )
        if (identity != protocols["off"]["data_identity"]
                or protocols["on"]["config"].get("hidden_dims") != protocols["off"]["config"].get("hidden_dims")
                or protocols["on"]["initial_or_resumed_model_sha256"] != protocols["off"]["initial_or_resumed_model_sha256"]
                or any(p["initial_or_resumed_model_sha256"] != expected_e0 for p in protocols.values())):
            raise RuntimeError("配对记录的训练样本或 E0 不一致")
        for i in range(common_epochs):
            records = {arm: items[i] for arm, items in histories.items()}
            traces = {}
            for arm, record in records.items():
                path = out / arm / record["counterfactual"]["path"]
                if record["epoch"] != i + 1 or file_hash(path) != record["counterfactual"]["sha256"]:
                    raise RuntimeError(f"第 {i + 1} 轮 {arm} 的逐图记录未通过校验")
                traces[arm] = json.loads(path.read_text(encoding="utf-8"))
            on = traces["on"]["on"]
            acute = traces["on"]["off"]
            off = traces["off"]["native"]
            delta = contrast(off["predictions"], on["predictions"], identity["labels"])
            s = traces["on"]["summary"]
            t_on = records["on"]["test"]["correct"] if records["on"].get("test") is not None else None
            t_off = records["off"]["test"]["correct"] if records["off"].get("test") is not None else None
            rows.append(dict(
                epoch=i + 1,
                train_on=on["correct"],
                train_acute_off=acute["correct"],
                train_off=off["correct"],
                test_on=t_on,
                test_off=t_off,
                gained_vs_off=delta["gained_correct"],
                lost_vs_off=delta["lost_correct"],
                acute_changed_predictions=s["changed_predictions"],
                only_when_on=s["correct_only_when_on"],
                only_when_acute_off=s["correct_only_when_off"],
                feedback_images=s["feedback_images"],
            ))
    write_json(out / "pair_history.json", dict(completed_epochs={k: len(v) for k, v in histories.items()},
                                               common_epochs=common_epochs, epochs=rows))
    summary_report = _summarize_pair_windows(out, rows, common_epochs)
    write_json(out / "pair_evaluation.json", summary_report)
    print(f"Aligned {common_epochs} completed epochs -> {out / 'pair_history.json'} & {out / 'pair_evaluation.json'}", flush=True)


def paired_run(args, parser):
    out = args.output_dir
    if out is None:
        if args.resume:
            parser.error("--resume 需同时指定已有 --output-dir")
        out = (Path(__file__).resolve().parent / "runs" / f"{args.preset}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
        args.output_dir = out
    if any((path / "STOP").exists() for path in (out, *out.parents)):
        parser.error("输出目录或上级目录已标记 STOP，请检查本次试验目录")
    out.mkdir(parents=True, exist_ok=True)
    with _training_lock(out / ".pair.lock"):
        opts = make_spec(args, True)
        threads = int(getattr(args, "threads", 1) or 1)
        cfg_check = configuration(opts, opts["seed"], threads, args.data_root)
        expected_e0, _ = expected_initial_hashes(cfg_check, opts["lr_policy"])
        _, _, _, id_check = loaders(cfg_check, test_batch_size=64, frozen_batch_size=64)
        ds_hashes = dataset_hashes(id_check)
        verify_dataset_hashes(cfg_check, ds_hashes)
        # The data/output locations may move, but the scientific parameters and loaded code must match.
        for key in ("data_root", "run_root"):
            opts["overrides"].pop(key)
        manifest = dict(preset=args.preset, on_spec=opts, off_difference={"recurrent_forward_enabled": False},
                        expected_e0_sha256=expected_e0, dataset_hashes=ds_hashes,
                        code_identity=code_identity())
        manifest_path = out / "pair_protocol.json"
        if args.resume:
            if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                parser.error("配方、代码、运行环境或配对目录与原记录不符")
            if any((out / arm / "STOP").exists() for arm in ("on", "off")):
                parser.error("一侧训练目录存在 STOP，配对已暂停")
        else:
            if any(p.name != ".pair.lock" for p in out.iterdir()):
                parser.error("输出目录已有内容，请指定新目录或用 --resume")
            write_json(manifest_path, manifest)
        print(f"配对输出目录 {out}", flush=True)
        workers = []
        def pause(signum=None, frame=None):
            # 'touch' preserves any user-written stop reason.
            (out / "STOP").touch(exist_ok=True)
        previous = {sig: signal.signal(sig, pause) for sig in (signal.SIGINT, signal.SIGTERM)}
        separate_group = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                          if os.name == "nt" else dict(start_new_session=True))
        try:
            for arm in ("on", "off"):
                command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:],
                           "--output-dir", str(out), "--_arm", arm]
                workers.append(subprocess.Popen(command, **separate_group))
            while any(worker.poll() is None for worker in workers):
                if any(worker.returncode not in (None, 0) for worker in workers):
                    pause()
                time.sleep(0.5)
        finally:
            if any(worker.poll() is None for worker in workers):
                pause()
                for worker in workers:
                    worker.wait()
            for sig, previous_handler in previous.items():
                signal.signal(sig, previous_handler)
        consolidate(out)
        if any(worker.returncode for worker in workers):
            raise SystemExit("一侧训练异常；另一侧已在轮末暂停。请检查终端错误及本配对目录中的 result.json")



# ==============================================================================
# Publication-Grade Live Plotting & Default Fastest Hybrid CPU+GPU Orchestration
# ==============================================================================

def _default_data_root() -> Path:
    env_p = os.environ.get("SNN_DATA_ROOT")
    if env_p:
        return Path(env_p)
    for cand in (
        Path(__file__).resolve().parent / "data",
        Path(__file__).resolve().parent.parent / "data",
    ):
        if (cand / "MNIST" / "raw").is_dir():
            return cand
    return Path("./data")


class PublicationLivePlotter:
    """Real-time, main-thread, publication-grade (Nature/NeurIPS style) 1x2 Train & Test Accuracy plotter."""

    COLOR_ON = "#005A9C"       # Deep academic sapphire blue (colorblind-safe)
    COLOR_OFF = "#C84B31"      # Publication terracotta vermilion (colorblind-safe)
    COLOR_FILL = "#0072B2"     # Soft translucent capacity-gain band
    COLOR_GRID = "#E6EAF0"     # Subtle major gridline
    COLOR_SPINE = "#222222"    # Crisp journal axis frame

    def __init__(
        self,
        preset: str,
        train_size: int,
        hidden_size: int,
        max_epochs: int,
        out_dir: Path,
        custom_plot_path: Path | None = None,
        enable_window: bool = True,
    ) -> None:
        import matplotlib
        has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.name == "nt")
        self.want_window = bool(enable_window and has_display)
        if not self.want_window:
            try:
                matplotlib.use("Agg", force=False)
            except Exception:
                pass
        import matplotlib.pyplot as plt
        from matplotlib.ticker import AutoMinorLocator, MaxNLocator

        self.plt = plt
        self._AutoMinorLocator = AutoMinorLocator
        self._MaxNLocator = MaxNLocator
        self.preset = preset
        self.train_size = train_size
        self.hidden_size = hidden_size
        self.max_epochs = max_epochs
        self.out_dir = out_dir
        self.custom_plot_path = custom_plot_path

        self.data: dict[str, dict[str, dict[int, float]]] = {
            "on": {"train": {}, "test": {}},
            "off": {"train": {}, "test": {}},
        }
        self._dirty = False
        self._last_disk_save = 0.0
        self._fill_tr = None
        self._fill_te = None

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "axes.edgecolor": self.COLOR_SPINE,
                "axes.linewidth": 0.95,
                "xtick.color": self.COLOR_SPINE,
                "ytick.color": self.COLOR_SPINE,
                "text.color": "#1A1A1A",
            }
        )

        self.has_window = False
        if self.want_window:
            try:
                plt.ion()
                self.fig, (self.ax_tr, self.ax_te) = plt.subplots(1, 2, figsize=(10.6, 4.35), dpi=130)
                if hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager is not None:
                    try:
                        self.fig.canvas.manager.set_window_title(
                            f"MNIST SNN Recurrent Capacity — {preset} (P={train_size:,}, H={hidden_size})"
                        )
                    except Exception:
                        pass
                self.has_window = True
            except Exception:
                try:
                    plt.close("all")
                except Exception:
                    pass
                matplotlib.use("Agg", force=True)
                import matplotlib.pyplot as plt2
                self.plt = plt2
                self.fig, (self.ax_tr, self.ax_te) = self.plt.subplots(1, 2, figsize=(10.6, 4.35), dpi=150)
        else:
            self.fig, (self.ax_tr, self.ax_te) = plt.subplots(1, 2, figsize=(10.6, 4.35), dpi=150)

        self.fig.patch.set_facecolor("#FFFFFF")
        self.fig.subplots_adjust(left=0.072, right=0.982, bottom=0.145, top=0.875, wspace=0.195)
        self._setup_axes()
        self._render(force_disk=False)

    def _setup_axes(self) -> None:
        x_hi = max(5, self.max_epochs)
        x_ticks = [0, 20, 40, 60, 80, 100] if self.max_epochs == 100 else None

        for idx, (ax, tag, title_str) in enumerate(
            (
                (self.ax_tr, "a", f"Training Accuracy (P = {self.train_size:,}, H = {self.hidden_size:,})"),
                (self.ax_te, "b", f"Test Accuracy (n = 10,000, H = {self.hidden_size:,})"),
            )
        ):
            ax.set_facecolor("#FFFFFF")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(self.COLOR_SPINE)
            ax.spines["bottom"].set_color(self.COLOR_SPINE)
            ax.spines["left"].set_linewidth(0.95)
            ax.spines["bottom"].set_linewidth(0.95)

            ax.tick_params(axis="both", which="major", direction="out", length=4.0, width=0.9, labelsize=9.5, pad=3.5)
            ax.tick_params(axis="both", which="minor", direction="out", length=2.2, width=0.65)
            ax.xaxis.set_minor_locator(self._AutoMinorLocator(2))
            ax.yaxis.set_minor_locator(self._AutoMinorLocator(2))
            ax.grid(True, which="major", linestyle="-", linewidth=0.6, color=self.COLOR_GRID, zorder=0)

            ax.set_xlim(0.0, x_hi + 1.5)
            if x_ticks is not None:
                ax.set_xticks(x_ticks)
            else:
                ax.xaxis.set_major_locator(self._MaxNLocator(nbins=6, integer=True))

            ax.set_xlabel("Epoch", fontsize=10.5, labelpad=6, color="#1A1A1A")
            ax.set_ylabel("Accuracy (%)" if idx == 0 else "Accuracy (%)", fontsize=10.5, labelpad=5, color="#1A1A1A")
            ax.set_title(title_str, fontsize=11.0, fontweight="semibold", pad=8, color="#1A1A1A")
            ax.text(
                -0.118,
                1.055,
                tag,
                transform=ax.transAxes,
                fontsize=13.0,
                fontweight="bold",
                va="top",
                ha="left",
                color="#111111",
            )

        self.ax_tr.axhline(100.0, color="#9AA2AC", linestyle=":", linewidth=0.8, zorder=1)

        (self.line_tr_on,) = self.ax_tr.plot(
            [], [], color=self.COLOR_ON, linewidth=1.95, solid_capstyle="round", label="Recurrent (ON)", zorder=4
        )
        (self.line_tr_off,) = self.ax_tr.plot(
            [], [], color=self.COLOR_OFF, linewidth=1.65, linestyle=(0, (4.2, 2.2)), label="Feedforward (OFF)", zorder=3
        )
        (self.peak_tr_on,) = self.ax_tr.plot(
            [], [], linestyle="none", marker="o", markersize=4.8,
            markerfacecolor="#FFFFFF", markeredgecolor=self.COLOR_ON, markeredgewidth=1.45, zorder=5
        )

        (self.line_te_on,) = self.ax_te.plot(
            [], [], color=self.COLOR_ON, linewidth=1.95, solid_capstyle="round", label="Recurrent (ON)", zorder=4
        )
        (self.line_te_off,) = self.ax_te.plot(
            [], [], color=self.COLOR_OFF, linewidth=1.65, linestyle=(0, (4.2, 2.2)), label="Feedforward (OFF)", zorder=3
        )
        (self.peak_te_on,) = self.ax_te.plot(
            [], [], linestyle="none", marker="o", markersize=4.8,
            markerfacecolor="#FFFFFF", markeredgecolor=self.COLOR_ON, markeredgewidth=1.45, zorder=5
        )

        self.ax_tr.set_ylim(84.0, 100.5)
        self.ax_te.set_ylim(82.0, 96.0)

    def ingest_event(self, ev: dict) -> None:
        arm = ev.get("arm")
        if arm not in ("on", "off"):
            return
        ep = int(ev["epoch"])
        if ev.get("train_acc") is not None:
            self.data[arm]["train"][ep] = float(ev["train_acc"])
            self._dirty = True
        if ev.get("test_acc") is not None:
            self.data[arm]["test"][ep] = float(ev["test_acc"])
            self._dirty = True

    @staticmethod
    def _compute_clean_ylim(vals: list[float], right_vals: list[float], is_train: bool) -> tuple[float, float]:
        if not vals:
            return (84.0, 100.5) if is_train else (82.0, 96.0)
        vmin = min(vals)
        vmax = max(vals)
        if len(vals) >= 6:
            sorted_v = sorted(vals)
            p05 = sorted_v[max(0, int(0.03 * len(sorted_v)))]
            if vmax > 88.0 and vmin < p05 - 5.0:
                vmin = min(vmin, p05)
        span = max(3.5, vmax - vmin)
        lo = math.floor((vmin - 0.12 * span) * 2.0) / 2.0
        lo = max(0.0, min(lo, 90.0 if is_train else 87.0))
        if is_train:
            hi = 100.55 if vmax >= 97.5 else min(100.55, math.ceil((vmax + 0.16 * span) * 2.0) / 2.0)
        else:
            hi = min(100.4, math.ceil((vmax + 0.18 * span) * 2.0) / 2.0)
            hi = max(hi, lo + 5.0)
        # Ensure lower-right legend box (~28% height in x >= 0.36 * max_epochs) never overlaps decaying OFF curve
        if right_vals:
            rmin = min(right_vals)
            clearance_lo = math.floor((rmin - 0.42 * max(3.5, hi - rmin)) * 2.0) / 2.0
            lo = max(0.0, min(lo, clearance_lo))
        return (lo, hi)

    def _update_panel(self, kind: str, ax, line_on, line_off, peak_on_marker, prev_fill):
        d_on = self.data["on"][kind]
        d_off = self.data["off"][kind]
        xs_on = sorted(d_on)
        ys_on = [d_on[e] for e in xs_on]
        xs_off = sorted(d_off)
        ys_off = [d_off[e] for e in xs_off]

        line_on.set_data(xs_on, ys_on)
        line_off.set_data(xs_off, ys_off)

        # Sparse test evaluation support: show subtle markers if evaluated less often than every 2 epochs
        if kind == "test":
            sparse_on = len(xs_on) >= 2 and (xs_on[-1] - xs_on[0]) > 1.8 * max(1, len(xs_on) - 1)
            sparse_off = len(xs_off) >= 2 and (xs_off[-1] - xs_off[0]) > 1.8 * max(1, len(xs_off) - 1)
            line_on.set_marker("o" if sparse_on else "None")
            line_on.set_markersize(3.4)
            line_off.set_marker("s" if sparse_off else "None")
            line_off.set_markersize(3.1)

        if ys_on:
            pk_ep = max(xs_on, key=lambda e: (d_on[e], -e))
            peak_on_marker.set_data([pk_ep], [d_on[pk_ep]])
        else:
            peak_on_marker.set_data([], [])

        if prev_fill is not None:
            try:
                prev_fill.remove()
            except Exception:
                pass
            prev_fill = None

        common_eps = sorted(set(xs_on) & set(xs_off))
        if len(common_eps) >= 2:
            c_on = np.array([d_on[e] for e in common_eps], dtype=np.float64)
            c_off = np.array([d_off[e] for e in common_eps], dtype=np.float64)
            prev_fill = ax.fill_between(
                common_eps, c_off, c_on, where=(c_on >= c_off),
                interpolate=True, color=self.COLOR_FILL, alpha=0.10, linewidth=0.0, zorder=2
            )

        all_vals = ys_on + ys_off
        r_cut = max(2, int(0.36 * self.max_epochs))
        right_vals = [d_on[e] for e in xs_on if e >= r_cut] + [d_off[e] for e in xs_off if e >= r_cut]
        lo, hi = self._compute_clean_ylim(all_vals, right_vals, is_train=(kind == "train"))
        ax.set_ylim(lo, hi)

        # Journal-clean legend labels & header summary inside lower-right whitespace
        late_lo = max(1, self.max_epochs - 19)
        late_on = [d_on[e] for e in xs_on if e >= late_lo] if (xs_on and xs_on[-1] >= late_lo and self.max_epochs >= 40) else []
        late_off = [d_off[e] for e in xs_off if e >= late_lo] if (xs_off and xs_off[-1] >= late_lo and self.max_epochs >= 40) else []

        if ys_on:
            ref_on = (sum(late_on) / len(late_on)) if len(late_on) >= 5 else ys_on[-1]
            lbl_on = f"Recurrent (ON)   {ref_on:.2f}% (peak {max(ys_on):.2f}%)"
        else:
            lbl_on = "Recurrent (ON)"
        if ys_off:
            ref_off = (sum(late_off) / len(late_off)) if len(late_off) >= 5 else ys_off[-1]
            lbl_off = f"Feedforward (OFF)  {ref_off:.2f}%"
        else:
            lbl_off = "Feedforward (OFF)"

        line_on.set_label(lbl_on)
        line_off.set_label(lbl_off)

        leg_title = None
        if len(late_on) >= 5 and len(late_off) >= 5:
            m_on = sum(late_on) / len(late_on)
            m_off = sum(late_off) / len(late_off)
            delta = m_on - m_off
            if kind == "train" and (100.0 - m_off) > 0.05:
                gap_exp = 100.0 * delta / (100.0 - m_off)
                leg_title = f"E{late_lo}–{self.max_epochs} Δ = {delta:+.2f}%  (GapExp {gap_exp:+.1f}%)"
            else:
                leg_title = f"E{late_lo}–{self.max_epochs} Δ = {delta:+.2f}%"
        elif common_eps:
            ep_last = common_eps[-1]
            delta = d_on[ep_last] - d_off[ep_last]
            leg_title = f"Epoch {ep_last}/{self.max_epochs} · Δ = {delta:+.2f}%"

        leg = ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="#FFFFFF",
            framealpha=0.90,
            edgecolor="#DCE1E8",
            fancybox=False,
            borderpad=0.48,
            labelspacing=0.34,
            handlelength=2.1,
            fontsize=8.7,
            title=leg_title,
            title_fontsize=8.6,
        )
        leg.get_frame().set_linewidth(0.75)
        if leg_title is not None:
            leg.get_title().set_color(self.COLOR_ON)
            leg.get_title().set_fontweight("semibold")

        return prev_fill

    def _atomic_savefig(self, path: Path, dpi: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp{path.suffix}")
        self.fig.savefig(tmp, dpi=dpi, facecolor="#FFFFFF", bbox_inches=None)
        os.replace(tmp, path)

    def _render(self, force_disk: bool = False) -> None:
        self._fill_tr = self._update_panel(
            "train", self.ax_tr, self.line_tr_on, self.line_tr_off, self.peak_tr_on, self._fill_tr
        )
        self._fill_te = self._update_panel(
            "test", self.ax_te, self.line_te_on, self.line_te_off, self.peak_te_on, self._fill_te
        )
        if self.has_window:
            try:
                self.fig.canvas.draw_idle()
                self.fig.canvas.flush_events()
            except Exception:
                self.has_window = False

        now = time.monotonic()
        if force_disk or (self._dirty and (now - self._last_disk_save) >= 1.5):
            live_png = self.out_dir / f"train_test_accuracy_{self.max_epochs}ep.png"
            try:
                self._atomic_savefig(live_png, dpi=180)
                self._last_disk_save = now
            except Exception:
                pass
        self._dirty = False

    def pump(self) -> None:
        if self._dirty:
            self._render(force_disk=False)
        elif self.has_window:
            try:
                self.fig.canvas.flush_events()
            except Exception:
                self.has_window = False

    def finalize_and_save(self) -> list[Path]:
        self._render(force_disk=False)
        saved_paths: list[Path] = []
        ep_tag = f"{self.max_epochs}ep"
        targets = [
            (self.out_dir / f"train_test_accuracy_{ep_tag}.png", 600),
            (self.out_dir / f"train_test_accuracy_{ep_tag}.pdf", 600),
        ]
        if self.custom_plot_path is not None:
            cp = self.custom_plot_path.expanduser().resolve()
            targets.append((cp, 600))
            if cp.suffix.lower() == ".png":
                targets.append((cp.with_suffix(".pdf"), 600))
            elif cp.suffix.lower() == ".pdf":
                targets.append((cp.with_suffix(".png"), 600))
        else:
            suffix_p = "" if self.train_size == 10000 else f"_P{self.train_size}"
            canonical_base = Path(__file__).resolve().parent / "figures" / f"mnist_snn_capacity_best{suffix_p}_H{self.hidden_size}_{ep_tag}"
            targets.append((canonical_base.with_suffix(".png"), 600))
            targets.append((canonical_base.with_suffix(".pdf"), 600))

        seen = set()
        for p, dpi in targets:
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            self._atomic_savefig(rp, dpi=dpi)
            saved_paths.append(rp)

        if self.has_window:
            try:
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
            except Exception:
                pass
        self.plt.close(self.fig)
        return saved_paths


def paired_run_best(args, parser):
    """Execute paired ON/OFF SNN capacity run using fastest Hybrid CPU+GPU engine by default + live publication plotting."""
    import queue

    cap_dir = Path(__file__).resolve().parent
    fast_available = (cap_dir / "mnist_snn_capacity_fast.py").is_file() and (cap_dir / "fast_kernels").is_dir()

    req_backend = getattr(args, "backend", "hybrid")
    if args.resume and req_backend != "pytorch-cpu":
        req_backend = "pytorch-cpu"

    if req_backend in ("hybrid", "auto", "gpu", "cpu", "pytorch-gpu") and fast_available:
        if str(cap_dir) not in sys.path:
            sys.path.insert(0, str(cap_dir))
        sys.modules.setdefault("mnist_snn_capacity", sys.modules[__name__])
        import mnist_snn_capacity as base_msc
        base_msc.PRESETS.update(PRESETS)
        base_msc.PRESET_BENCHMARKS.update(PRESET_BENCHMARKS)
        base_msc.MODEL_PARAMS["train_size"] = MODEL_PARAMS["train_size"]
        base_msc.DEFAULT_PRESET = DEFAULT_PRESET
        if args.train_size is None:
            args.train_size = int(MODEL_PARAMS["train_size"])
        import mnist_snn_capacity_fast as fast_eng
        from fast_kernels import snn_native_bridge as _bridge

        eff_backend = req_backend
        if eff_backend in ("auto", "hybrid"):
            eff_backend = "hybrid" if torch.cuda.is_available() else "cpu"
        elif eff_backend == "gpu" and not torch.cuda.is_available():
            eff_backend = "cpu"
        if eff_backend in ("hybrid", "gpu"):
            try:
                _bridge.load_cuda_lib()
            except Exception as _e:
                print(f"[BestEngine] CUDA kernel unavailable ({_e}); falling back to C++ AVX2 CPU.", flush=True)
                eff_backend = "cpu"
        if eff_backend in ("hybrid", "cpu"):
            try:
                _bridge.load_cpu_lib()
            except Exception as _e:
                print(f"[BestEngine] C++ AVX2 compiler unavailable ({_e}); falling back to PyTorch.", flush=True)
                eff_backend = "pytorch-cpu"
        args.backend = eff_backend

        if args.output_dir is None and args.io_mode != "memory":
            args.output_dir = (cap_dir / "runs_fast" / f"{args.preset}_{eff_backend}_{datetime.now():%Y%m%d_%H%M%S}").resolve()
        plot_dir = args.output_dir if args.output_dir is not None else (cap_dir / "runs_fast")
        if args.live_plot or args.io_mode != "memory":
            plot_dir.mkdir(parents=True, exist_ok=True)

        spec_preview = make_spec(args, True)
        train_sz = int(spec_preview["overrides"]["train_size"])
        hid_sz = int(spec_preview["overrides"]["hidden_dims"][0])

        if not args.quiet:
            print(
                f"[BestEngine] preset={args.preset} | backend={eff_backend} (Hybrid CPU AVX2 + Async CUDA GPU) | "
                f"P={train_sz} | H={hid_sz} | epochs={args.max_epochs} | test_every={args.test_every_epochs} | live_plot={args.live_plot}",
                flush=True,
            )

        plotter = None
        ev_queue: queue.Queue = queue.Queue()
        if args.live_plot:
            plotter = PublicationLivePlotter(
                preset=args.preset,
                train_size=train_sz,
                hidden_size=hid_sz,
                max_epochs=args.max_epochs,
                out_dir=plot_dir,
                custom_plot_path=args.plot_path,
                enable_window=(not args.no_live_window),
            )

        def _on_epoch(ev: dict) -> None:
            if plotter is not None:
                ev_queue.put(ev)

        def _pump_main() -> None:
            if plotter is None:
                return
            while True:
                try:
                    ev = ev_queue.get_nowait()
                    plotter.ingest_event(ev)
                except queue.Empty:
                    break
            plotter.pump()

        result = fast_eng.paired_run_fast(
            args,
            parser,
            epoch_callback=(_on_epoch if plotter is not None else None),
            main_thread_pump=(_pump_main if plotter is not None else None),
        )
        if plotter is not None:
            _pump_main()
            saved = plotter.finalize_and_save()
            if not args.quiet:
                print(f"[LivePlot] Saved publication-grade {args.max_epochs}-epoch Train/Test Accuracy figure:", flush=True)
                for sp in saved:
                    print(f"  -> {sp}", flush=True)
        return result

    # Fallback: Pure PyTorch reference engine with live history.json polling on the main thread
    if args.output_dir is None:
        if args.resume:
            parser.error("--resume 需同时指定已有 --output-dir")
        args.output_dir = (cap_dir / "runs" / f"{args.preset}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    spec_preview = make_spec(args, True)
    train_sz = int(spec_preview["overrides"]["train_size"])
    hid_sz = int(spec_preview["overrides"]["hidden_dims"][0])
    plotter = (
        PublicationLivePlotter(
            preset=args.preset,
            train_size=train_sz,
            hidden_size=hid_sz,
            max_epochs=args.max_epochs,
            out_dir=out,
            custom_plot_path=args.plot_path,
            enable_window=(not args.no_live_window),
        )
        if args.live_plot
        else None
    )
    seen_counts = {"on": 0, "off": 0}

    def _poll_histories() -> None:
        if plotter is None:
            return
        for arm in ("on", "off"):
            hp = out / arm / "history.json"
            if hp.is_file():
                try:
                    rows = json.loads(hp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if len(rows) > seen_counts[arm]:
                    for r in rows[seen_counts[arm] :]:
                        te = r.get("test")
                        plotter.ingest_event(
                            dict(
                                arm=arm,
                                epoch=r["epoch"],
                                train_acc=r["train"]["acc"],
                                test_acc=(te["acc"] if te is not None else None),
                            )
                        )
                    seen_counts[arm] = len(rows)
        plotter.pump()

    # Delegate subprocess workers while pumping live plot in parent loop
    if any((path / "STOP").exists() for path in (out, *out.parents)):
        parser.error("输出目录或上级目录已标记 STOP，请检查本次试验目录")
    with _training_lock(out / ".pair.lock"):
        opts = make_spec(args, True)
        threads = int(getattr(args, "threads", 1) or 1)
        cfg_check = configuration(opts, opts["seed"], threads, args.data_root)
        expected_e0, _ = expected_initial_hashes(cfg_check, opts["lr_policy"])
        _, _, _, id_check = loaders(cfg_check, test_batch_size=64, frozen_batch_size=64)
        ds_hashes = dataset_hashes(id_check)
        verify_dataset_hashes(cfg_check, ds_hashes)
        for key in ("data_root", "run_root"):
            opts["overrides"].pop(key)
        manifest = dict(
            preset=args.preset,
            on_spec=opts,
            off_difference={"recurrent_forward_enabled": False},
            expected_e0_sha256=expected_e0,
            dataset_hashes=ds_hashes,
            code_identity=code_identity(),
        )
        manifest_path = out / "pair_protocol.json"
        if args.resume:
            if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                parser.error("配方、代码、运行环境或配对目录与原记录不符")
        else:
            if any(p.name != ".pair.lock" for p in out.iterdir()):
                parser.error("输出目录已有内容，请指定新目录或用 --resume")
            write_json(manifest_path, manifest)
        print(f"配对输出目录 {out}", flush=True)
        workers = []
        def pause(signum=None, frame=None):
            (out / "STOP").touch(exist_ok=True)
        previous = {sig: signal.signal(sig, pause) for sig in (signal.SIGINT, signal.SIGTERM)}
        separate_group = (
            dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else dict(start_new_session=True)
        )
        child_argv = [
            a for a in sys.argv[1:]
            if a not in ("--live-plot", "--no-live-plot", "--no-live-window")
        ]
        try:
            for arm in ("on", "off"):
                command = [
                    sys.executable, str(Path(__file__).resolve()), *child_argv,
                    "--backend", "pytorch-cpu", "--no-live-plot", "--output-dir", str(out), "--_arm", arm,
                ]
                workers.append(subprocess.Popen(command, **separate_group))
            while any(worker.poll() is None for worker in workers):
                if any(worker.returncode not in (None, 0) for worker in workers):
                    pause()
                _poll_histories()
                time.sleep(0.2)
        finally:
            if any(worker.poll() is None for worker in workers):
                pause()
                for worker in workers:
                    worker.wait()
            for sig, previous_handler in previous.items():
                signal.signal(sig, previous_handler)
        consolidate(out)
        if plotter is not None:
            _poll_histories()
            saved = plotter.finalize_and_save()
            for sp in saved:
                print(f"[LivePlot] Saved -> {sp}", flush=True)
        if any(worker.returncode for worker in workers):
            raise SystemExit("一侧训练异常；另一侧已在轮末暂停。请检查终端错误及本配对目录中的 result.json")

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", choices=list(PRESETS), default=DEFAULT_PRESET, help=f"Built-in model preset (default: {DEFAULT_PRESET})")
    parser.add_argument("--data-root", type=Path, default=_default_data_root(), help="MNIST dataset directory (auto-downloads if missing)")
    parser.add_argument("--output-dir", type=Path, help="Output directory for paired run records (default: ./runs_fast/<timestamp>)")
    parser.add_argument("--resume", action="store_true", help="Resume an existing paired run from --output-dir")
    parser.add_argument("--max-epochs", type=int, default=100, help="Number of training epochs in [1, 100] (default: 100)")
    parser.add_argument("--train-size", type=int, default=None, help="Training sample count P in [1, 60000] (default: 10000)")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads per arm for online batch_size=1 step (default: 1)")
    parser.add_argument("--test-every-epochs", type=int, default=1, help="Official 10,000 test evaluation interval in epochs (default: 1)")
    parser.add_argument("--backend", choices=("hybrid", "auto", "gpu", "cpu", "pytorch-cpu", "pytorch-gpu"), default="hybrid",
                        help="Execution engine (default: hybrid — CPU AVX2 serial online + async CUDA GPU frozen evaluation)")
    parser.add_argument("--io-mode", choices=("fast", "full", "memory"), default="fast",
                        help="Artifact I/O mode (default: fast — saves JSON histories/probes without intermediate .pt overhead)")
    parser.add_argument("--eval-threads", type=int, default=2, help="OpenMP threads per arm in pure CPU evaluation mode")
    parser.add_argument("--live-plot", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable live publication-grade Train & Test Accuracy plotting and auto-save (default: True)")
    parser.add_argument("--no-live-window", action="store_true", help="Render and save plots headlessly without opening a GUI window")
    parser.add_argument("--plot-path", type=Path, default=None, help="Custom output path for saved 600-DPI PNG & vector PDF figure")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-epoch stdout logs")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--list-presets", action="store_true", help="List all built-in presets and active bio-inspired features")
    modes.add_argument("--show-config", action="store_true", help="Print resolved ON/OFF configuration JSON and exit")
    modes.add_argument("--check", action="store_true", help="Verify dataset hashes, identical E0 initialization, and E0 probes")
    parser.add_argument("--hidden-size", type=int, help="Hidden neuron count H in [1, 1000]")
    parser.add_argument("--refractory-steps", type=int, help="Post-spike refractory steps")
    parser.add_argument("--output-threshold", type=float, help="Output LIF firing threshold")
    parser.add_argument("--input-lr", type=float, help="Input-to-hidden learning rate")
    parser.add_argument("--feedback-lr", type=float, help="Recurrent learning rate")
    parser.add_argument("--output-lr", type=float, help="Hidden-to-output learning rate")
    parser.add_argument("--rec-oja-idle-gamma", type=float, help="Heterosynaptic Oja decay ratio on idle recurrent steps [0, 1]")
    parser.add_argument("--hidden-adapt-jump", type=float, help="Short-term firing threshold adaptation jump >= 0")
    parser.add_argument("--out-syn-beta", type=float, help="Output synaptic current filtering decay [0, 1)")
    parser.add_argument("--out-lateral-inh", type=float, help="Readout lateral inhibition strength [0, 2]")
    parser.add_argument("--rec-apical-gain", type=float, help="Apical-basal dendritic coincidence gain >= 0")
    parser.add_argument("--rec-lateral-inh", type=float, help="Recurrent E-I mean lateral inhibition [0, 2]")
    parser.add_argument("--rpe-rival-tau", type=float, help="Dopaminergic rival-margin RPE gating scale >= 0")
    parser.add_argument("--rec-ne-boost", type=float, help="Multi-hop NE recurrent consolidation boost >= 0")
    parser.add_argument("--out-rival-ltd", type=float, help="Striatal D2 runner-up rival anti-Hebbian LTD strength >= 0")
    parser.add_argument("--in-err-ach", type=float, help="Cholinergic error-driven sensory Oja learning ratio >= 0")
    parser.add_argument("--out-d2-surround", type=float, help="Multi-rival surround anti-Hebbian suppression >= 0")
    parser.add_argument("--rec-apical-sat", type=float, help="Apical plateau saturation scale >= 0")
    parser.add_argument("--rec-surprise-boost", type=float, help="Surprise-modulated recurrent consolidation gain >= 0")
    parser.add_argument("--rec-homeo-floor", type=float, help="Recurrent row-L1 homeostatic floor ratio [0, 1]")
    parser.add_argument("--out-urgency-hold", type=float, help="Initial decision threshold urgency hold gain [0, 5]")
    parser.add_argument("--input-oja-beta", type=float, help="Input layer Oja damping coefficient > 0")
    parser.add_argument("--rec-oja-beta", type=float, help="Recurrent layer Oja damping coefficient > 0")
    parser.add_argument("--ff-std-drop", type=float, help="Feedforward short-term synaptic depression drop [0, 1]")
    parser.add_argument("--ff-std-floor", type=float, help="Feedforward short-term depression floor [0, 1]")
    parser.add_argument("--rec-sqrt-k-scale", type=float, help="Sparse fan-in scaling interpolation toward sqrt(k) [0, 2]")
    parser.add_argument("--rec-err-apical", type=float, help="Three-factor apical broadcast error plasticity gain >= 0")
    parser.add_argument("--rec-err-recruit", type=float, help="Apical recruitment ratio for silent target neurons [0, 2]")
    parser.add_argument("--rec-signed-limit", type=float, help="Signed inhibitory recurrent lower bound magnitude [0, 2]")
    parser.add_argument("--out-spike-target", type=int, help="Cumulative output spikes required for classification [1..8]")
    parser.add_argument("--port-split-frac", type=float, help="Dedicated input/output subpopulation split fraction [0, 0.4]")
    parser.add_argument("--port-rec-thr-scale", type=float, help="Threshold scale for pure recurrent subpopulation [0.05, 1.5]")
    parser.add_argument("--out-conflict-margin", type=float, help="Conflict margin gate for multi-hop disambiguation [0, 3]")
    parser.add_argument("--rpe-min-floor", type=float, help="Minimum RPE floor for high-margin samples [0, 1]")
    parser.add_argument("--post-onset-hops", type=int, help="Post-onset cortical deliberation hops [0..16]")
    parser.add_argument("--in-winner-spec", type=float, help="Somatic co-winner rank specialization gate [0, 1]")
    parser.add_argument("--_arm", choices=("on", "off"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.data_root = args.data_root.expanduser().resolve()
    if args.output_dir is not None:
        args.output_dir = args.output_dir.expanduser().resolve()
    if not 1 <= args.max_epochs <= 100:
        parser.error("--max-epochs must be an integer in [1, 100]")
    if args.train_size is not None and not 1 <= args.train_size <= 60000:
        parser.error("--train-size must be an integer in [1, 60000]")
    if args.threads < 1:
        parser.error("--threads must be a positive integer")
    for key in ("input_lr", "feedback_lr", "output_lr"):
        value = getattr(args, key)
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"--{key.replace('_', '-')} must be a finite non-negative number")
    if args.output_threshold is not None and (not math.isfinite(args.output_threshold) or args.output_threshold <= 0):
        parser.error("--output-threshold must be a finite positive number")
    if args.refractory_steps is not None and not 0 <= args.refractory_steps <= 64:
        parser.error("--refractory-steps must be an integer in [0, 64]")
    if args.hidden_size is not None and not 1 <= args.hidden_size <= 1000:
        parser.error("--hidden-size must be an integer in [1, 1000]")
    if args.list_presets:
        list_presets()
        return
    if args.show_config:
        print(json.dumps({arm: make_spec(args, arm == "on") for arm in ("on", "off")}, indent=2, ensure_ascii=False))
        return
    args.data_root.mkdir(parents=True, exist_ok=True)
    if args.check:
        check_only(args)
    elif args._arm:
        train_arm(args)
    else:
        paired_run_best(args, parser)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
