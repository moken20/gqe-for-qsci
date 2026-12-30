# Generative Circuit Design for Quantum-Selected Configuration Interaction

Training pipeline for **GQE (Generative Quantum Eigensolver) + QSCI (Quantum-Selected Configuration Interaction)** on molecular Hamiltonians.  
The entrypoint is `train.py` (Hydra), and quantum-circuit sampling is performed with **CUDA-Q**.
For more details, please refer to the full paper: Generative Circuit Design for Quantum-Selected Configuration Interaction.

![Workflow](figs/workflow.jpg)


## Requirement
- Python `>=3.10` (see `pyproject.toml`)
- Docker is the recommended setup, using the provided `dockerfile` based on `ghcr.io/nvidia/cudaqx:0.4.0`
- GPU acceleration requires an NVIDIA GPU with CUDA 12.8 support

## Installation (local)

This repository’s `Dockerfile` is based on `ghcr.io/nvidia/cudaqx:0.4.0`.

### build

For a CPU-only environment, build the image without specifying `TORCH_INDEX_URL`:

```bash
docker build -f dockerfile -t gqe_qsci .
```

For a GPU environment, specify the CUDA-enabled PyTorch index URL:

```bash
docker build -f dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  -t gqe_qsci .
```

### run

For CPU-only execution:

```bash
docker run -it --rm \
  -v "$(pwd):/workspace" \
  -w /workspace \
  gqe_qsci
```

For GPU execution:

```bash
docker run -it --rm \
  --gpus all \
  -v "$(pwd):/workspace" \
  -w /workspace \
  gqe_qsci
```
## Running (basic)

Hydra configs live under `configs/`. You can override them via `group=name` and/or `key=value`:

```bash
python train.py molecule=n2 trainer.max_iters=200
```

## Active-space transfer

Train a rotary policy in a smaller active space, then initialize the target
policy from its checkpoint. The checkpoint contains the ordered operator
vocabulary and the canonical RHF orbital metadata used to interpret it. The
source and target must have the same molecule, basis, electron count and
operator-pool settings; the source orbitals must be a prefix of the target
orbitals. Shared token IDs stay fixed. If a shared Pauli word and parameter
exist in the target pool, the target's excitation and angle are used. Missing
words retain their source identity with the corresponding target amplitude.
Resuming a run preserves its saved vocabulary and angles. Use only
checkpoints you trust.

```bash
export WANDB_MODE=offline  # Optional for local logging.
python train.py experiment=n2_transfer_source exp_tag=n2-source sampler.target=nvidia
python train.py experiment=n2_transfer_target exp_tag=n2-transfer sampler.target=nvidia \
  transfer.source_checkpoint=outputs/gqe-for-qsci/n2-source/models/last.ckpt
```

`transfer.initialization` affects only new embeddings:

- `new_virtual_orbital_matching` (default, original T2): keep the occupied spin
  orbitals, existing virtual spin orbitals, operator parameter and number of
  distinct replaced spatial orbitals fixed. Average the allowed source
  embeddings with normalized `exp(-orbital_energy_mismatch / orbital_energy_scale)`
  weights (default scale: `0.05` Ha), then rescale to their weighted average L2
  norm. Without a match, use the mean source excitation embedding, rescaled to
  the mean source excitation norm.
- `ranked_excitation_similarity`: rank excitations with the same rank and spin
  pattern by occupied-orbital overlap and virtual-orbital energy similarity.
  Mix the top five with a softmax of their scores (default scale: `1.0` Ha).
  If there are no matching
  candidates, use the mean of the source excitation embeddings, or random
  initialization if there are no source excitations.
- `random`: initialize new rows from the model's normal initialization
  distribution.

For ordinary scratch training, omit `transfer.source_checkpoint`. For a
scratch control with exactly the same ordered vocabulary as the transfer runs,
provide the same source checkpoint and set `transfer.reuse_weights=false`.
A transfer starts with fresh optimizer, replay and refinement state. A subsequent run with the same
target output directory and `trainer.load_checkpoint=true` resumes the target
run; it does not reapply the transfer.

## Reproducing the GQE-QSCI runs

On NVIDIA Linux, build the GPU image above and check the environment before
launching training:

```bash
docker run --rm --gpus all gqe_qsci python3 scripts/check_gpu.py
docker run --rm --gpus all -v "$(pwd):/workspace" -w /workspace gqe_qsci \
  bash scripts/smoke_transfer.sh outputs/transfer-smoke nvidia
```

The smoke run uses H₂, two iterations per run and a small policy. On a
Linux CPU installation with CUDA-Q, pass `qpp-cpu` instead of `nvidia`.
PyCI diagonalization uses the CPU in both cases.

For full runs, select a preset with `experiment=...` and use a distinct
`exp_tag` per condition and seed:

- `n2_transfer_source` / `n2_transfer_target`: 6-31G at 1.8 Å,
  `(10e,10o) → (10e,12o)`, determinant caps `2647 → 25621`.
- `h10_transfer_source` / `h10_transfer_target`: STO-6G pyramid at 1.5 Å,
  `(10e,8o) → (10e,10o)`, determinant caps `693 → 11000`.
  Both transfer target presets explicitly select `new_virtual_orbital_matching`
  with an orbital energy scale of `0.05` Ha (original T2).
- `n2_optimization`: STO-3G at 2.5 Å, 10 operators, 170 determinants.
- `n2_efficiency`: 140 operators and no effective determinant cap for the
  16-qubit spin sector. Override `molecule.geometry.bond_length` with `1.1`,
  `1.8` or `2.5`; vary `ngates` from 10 to 140 for gate efficiency or
  `qsci.max_dim` for compactness. The best circuit's ordered token IDs are
  recorded for re-sampling.
- `n2_scaling_28_qubits` / `n2_scaling_32_qubits`: 600 / 800 operators.
  Set `qsci.max_dim` separately for each point.
- `h10_compactness`: 600 operators. Select `molecule=h10_chain`,
  `molecule=h10_sheet` or `molecule=h10_pyramid` and set `qsci.max_dim`.
- `n2_batch_size`: set `trainer.num_samples` to a divisor of 1000 and
  `trainer.max_iters` to `1000 / trainer.num_samples`.

The H₁₀ transfer presets use 50 source and 300 target iterations with 10
updates per batch, plus one separate warmup batch per fresh run that is not
used for policy updates. Including warmup, these consume 51 million and
301 million shots, respectively. The N₂ presets use 50 source and 100 target
iterations with 30 updates per batch. Both use circuit lengths 150 and 300
and 100,000 shots per circuit. For each of five distinct seeds, train the
source once and use that checkpoint for all three initializers; run the
scratch control with the same target settings and seed.
GRPO here includes the top-three weighted NLL
and asymmetric clipping (`0.2`, `0.28`), unlike the paper's standalone
symmetric clipped objective. The presets cover the proposed method; they do
not regenerate the baseline curves or guarantee identical plotted values.

Each preset writes per-iteration metrics to `iterations/` in its output
directory, including the CASCI reference energy, vocabulary size and refined
energies. Aggregate five runs of **one** condition with:

```bash
python scripts/summarize_runs.py outputs/gqe-for-qsci/n2-transfer-seed-* > transfer.csv
```

The script counts separately recorded warmup shots and reports the mean and sample standard deviation of the best-so-far
energy error and flags vocabulary-size mismatches against the preset. The
transfer reference vocabulary sizes are `720 → 1422` for N₂ and `428 → 1172`
for H₁₀. The source-minus-target CASCI reference decreases are 33.0 and
137.4 mHa, respectively.


## Outputs and resuming (checkpoints / W&B)

By default (`configs/default.yaml`), outputs are written to:
- **Output dir**: `outputs/${project.name}/${exp_tag}`
- **Checkpoint**: `.../models/last.ckpt` (loaded if present)
- **Replay buffer**: `.../buffer.pkl`
- **W&B run id**: `.../run_id` (re-running in the same directory resumes with `resume='allow'`)

To resume:
- Run with the same `exp_tag` (i.e., the same `output` directory)
- Keep `trainer.load_checkpoint=true` (default)

Replay samples saved without an inverse temperature are discarded on resume
and replaced by fresh rollouts. If RHF stabilization changes the orbital basis,
regenerate the source checkpoint before transferring; an existing vocabulary
may no longer match the new orbitals.

Example (pin `exp_tag` for easy resuming):

```bash
python train.py molecule=n2 exp_tag=my-n2-run
```

To start fresh (do not load checkpoints):

```bash
python train.py trainer.load_checkpoint=false
```

## Upstream reference and attribution

This implementation is based in part on the CUDA-QX contribution proposed in
[NVIDIA/cudaqx PR #373](https://github.com/NVIDIA/cudaqx/pull/373).

In particular, the present codebase was informed by the upstream work on:

- GRPO-based training
- replay-buffer-based training flow
- variance-based temperature scheduling
- a modular training pipeline built on PyTorch Lightning


We gratefully acknowledge **NVIDIA** and the **CUDA-QX** contributors for making that work publicly available. Their engineering work and open development greatly helped this research codebase.


## License

This repository is distributed under the **Apache License 2.0**.

Because this project was developed with reference to, and may include derivative work from, **NVIDIA/cudaqx**, the repository keeps the corresponding license and attribution information in the top-level `LICENSE` and `NOTICE` files. If you redistribute or modify this code, please preserve those notices and clearly indicate your changes in modified files.

## Acknowledgments

A part of this work was performed for the Council for Science, Technology and Innovation (CSTI), Cross-ministerial Strategic Innovation Promotion Program (SIP), “Promoting the application of advanced quantum technology platforms to social issues” (funding agency: QST). The results presented in this work were obtained using the ABCI-Q of AIST G-QuAT.
RK would like to express gratitude to Kenji Sugisaki for insightful discussion.
