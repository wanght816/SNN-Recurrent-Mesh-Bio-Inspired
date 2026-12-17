# Exploring How Carbon-Based Small Models Learn

Today's large AI models achieve remarkable results by scaling up global backpropagation (BP) and massive batch compute. Biological brains, however, have neither backpropagation nor the luxury of accumulating large batches to average gradients—they essentially learn on the fly, one experience at a time (`batch_size = 1`). This project is a hands-on exploration of a simple question: with only `500–1,000` spiking neurons, zero backpropagation, and local online learning rules, how can a "carbon-based small model" reliably store memories and learn to generalize?

---

## 1. Feedforward SNN Bottlenecks & Single-Layer Recurrent Mesh Structure

Pure feedforward learning in Spiking Neural Networks (SNNs) is notoriously hard to scale in spatial depth without backpropagation: across many layers, discrete spikes quickly attenuate or drift, and there is no exact cross-layer gradient pathway. Instead of stacking spatial layers, we use a **single-layer recurrent architecture** to construct **temporal depth**. Once recurrent synapses interweave across the pool, the population topology resembles a dense **mesh / reticular network**, as illustrated below:

![Single-Layer Recurrent Mesh Architecture](./figures/recurrent_mesh_schematic.png)

---

## 2. Biologically Intuitive Foundations: Top-k Competitive Inhibition & Oja Homeostasis

- **Top-k Competitive Inhibition**: Mimics fast-spiking inhibitory interneurons; at each recurrent hop, only the most strongly depolarized ~`3.9%` of neurons fire (`k = 19` at `H = 500`; `k = 39` at `H = 1,000`) while suppressed neurons are reset, producing sparse, low-interference representations.
- **Oja Synaptic Homeostasis**: Couples local Hebbian potentiation with postsynaptic activity-dependent multiplicative decay, preventing runaway weight divergence during continuous online learning without global batch normalization.

---

## 3. Bio-Inspired Plasticity Mechanisms

Under a strictly fair dual-arm protocol (`Recurrent ON` vs. `Feedforward OFF` sharing the exact same initial weights and `batch_size = 1` sample stream, with zero artificial degradation of the `OFF` baseline), the following mechanisms are incorporated:

- **Co-Winner Rank Specialization (`in_winner_spec`)**: Primary strongly depolarized winners update at full rate while secondary co-winners adapt conservatively to preserve distinct receptive fields and prevent feature collapse.
- **Post-Onset Multi-Hop Deliberation (`post_onset_hops`)**: Allows the hidden pool to evolve for two recurrent hops after initial spike onset before triggering readout classification.
- **Three-Factor Apical Error Correction (`rec_err_apical`)**: On misclassified or low-margin samples, broadcasts readout class contrast in a single step ($W_{\text{out}}^\top$) to apical dendrites (with no temporal BPTT and no propagation to the input layer), updating only currently active presynaptic recurrent columns without erasing silent memories.
- **Dopaminergic Rival-Margin Gating (`rpe_rival_tau`)**: Automatically throttles plasticity on well-mastered, high-margin memories to resist online overwriting while focusing learning capacity on ambiguous boundary cases.
- **Rival Suppression & Signed Recurrence (`out_rival_ltd` / `rec_signed_limit`)**: Depresses the closest competing readout class and permits signed inhibitory recurrent synapses.
- **Dendritic Coincidence Gain, Lateral Inhibition & Surprise Consolidation (`rec_apical_gain` / `lateral_inh` / `rec_surprise_boost`)**: Optional synergistic extensions available in built-in presets for ablation and multi-feature exploration.

---

## 4. Results

### 4.1 `P = 10,000` Samples Over 100 Epochs (5 Core Bio-Features Only, `c1782`, Matched `H = 500` & `H = 1,000`)

Under continuous single-sample online learning across 10,000 training images with the exact same 5-bio-feature configuration (`c1782`), a `500`-neuron pool (`250K` recurrent synapses, panels **a–b**) stabilizes training memory at **`99.41%` (peak `99.62%`, `GapExp +92.6%` over `OFF 92.10%`)** and reaches **`92.94%` (peak `93.36%`)** on the 10,000 unseen official test images. Scaling that identical configuration to `1,000` neurons (`1M` recurrent synapses, panels **c–d**) raises `OFF` to `94.39%` while pushing recurrent `ON` to **`99.92%` mean training accuracy (peak `100.00%`, `GapExp +98.5%`)** and **`92.82%` (peak `93.24%`)** on unseen test images:

![P=10,000 100-Epoch Training and Test Accuracy](./figures/mnist_snn_capacity_best_100ep.png)

### 4.2 Full MNIST (`P = 60,000`) Over 100 Epochs (5 Core Bio-Features Only, `c1825`, Matched `H = 500` & `H = 1,000`)

Under continuous online learning across all 60,000 MNIST training images (6,000,000 single-sample updates per arm) with the exact same 5-bio-feature configuration (`c1825`), doubling hidden width without recurrence (`Feedforward OFF`) leaves late training accuracy unchanged at `89.12%`. Enabling recurrence (`ON`) at `H = 500` (panels **a–b**) sustains **`96.02%` training accuracy (peak `96.36%`, `GapExp +63.4%`)** and **`94.87%` unseen test accuracy (peak `95.36%`)**; scaling the identical configuration to `H = 1,000` (panels **c–d**) lifts training memory to **`98.22%` (peak `98.43%`, `+9.11%` over `OFF`, `GapExp +83.7%`)** and achieves **`95.51%` mean accuracy (peak `95.89%`, `+6.59%` over `OFF`)** on the 10,000 official unseen test images:

![Full MNIST P=60,000 100-Epoch Training and Test Accuracy](./figures/mnist_snn_full60k_100ep.png)

---

## 5. Future Exploration

Based on the current results, we will continue exploring additional bio-inspired mechanisms—though telling solid findings apart from noise in the biological research literature is no easy task.

---

## Repository Structure & Quick Start

```text
.
├── mnist_snn_capacity_best.py     # Main entry point (109 presets, Hybrid CPU+GPU default, live publication plotting)
├── mnist_snn_capacity_fast.py     # Heterogeneous CPU+GPU / CUDA / C++17 AVX2 execution scheduler
├── fast_kernels/                  # C++17 AVX2+FMA & CUDA kernels (auto-compiled on first run; falls back to PyTorch)
├── figures/                       # Architecture schematics & 100-epoch publication figures (PNG + vector PDF)
├── requirements.txt               # Python dependencies (torch, torchvision, numpy, matplotlib)
└── README.md                      # Project documentation
```

```bash
pip install -r requirements.txt

# 1. Default Hybrid CPU+GPU run on P=10,000 (c1782: H=500 default, or --hidden-size 1000 for matched H=1,000)
python mnist_snn_capacity_best.py
python mnist_snn_capacity_best.py --hidden-size 1000

# 2. Full MNIST (P=60,000) 100-epoch matched H=500 and H=1,000 runs (c1825)
python mnist_snn_capacity_best.py --preset c1825 --train-size 60000
python mnist_snn_capacity_best.py --preset c1825 --hidden-size 1000 --train-size 60000

# 3. List all 109 built-in presets or run initial-weight / probe symmetry verification
python mnist_snn_capacity_best.py --list-presets
python mnist_snn_capacity_best.py --check
```

**Please credit / cite the source if you reference or build upon this work.**
