# Generative Circuit Design for Quantum-Selected Configuration Interaction

GQE-QSCI for molecular Hamiltonians. Train with `train.py` (Hydra); sample circuits with CUDA-Q.

![Workflow](figs/workflow.jpg)


## Setup
Python 3.11+. The recommended Docker image is based on `python:3.11.18-slim-bookworm`.

**NVIDIA GPU** (Linux with GPU access in Docker):
```bash
docker build -f dockerfile \
  --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  -t gqe_qsci .
docker run --rm --gpus all gqe_qsci python3 scripts/check_gpu.py
docker run -it --rm --gpus all -v "$PWD:/workspace" -w /workspace gqe_qsci
```

**CPU** (Linux with CUDA-Q's `qpp-cpu` target):
```bash
docker build -f dockerfile -t gqe_qsci_cpu .
docker run -it --rm -v "$PWD:/workspace" -w /workspace gqe_qsci_cpu
```

## Train
```bash
python train.py molecule=n2 sampler.target=nvidia trainer.max_iters=200
```

For CPU, use `sampler.target=qpp-cpu trainer.precision=32-true`.

## Active-space transfer
```bash
python train.py experiment=h10_transfer_source exp_tag=h10-source sampler.target=nvidia
python train.py experiment=h10_transfer_target exp_tag=h10-transfer sampler.target=nvidia \
  transfer.source_checkpoint=outputs/gqe-for-qsci/h10-source/models/last.ckpt
```

- Requires the same molecule, basis, electron count and pool settings. Closed-shell RHF source orbitals must match the target prefix in order, phase and coefficients.
- Scratch baseline: `python train.py experiment=h10_from_scratch sampler.target=nvidia`. Pass the same `transfer.source_checkpoint` as above to match the transfer vocabulary without reusing weights.

## Checkpoints and W&B
Outputs: `outputs/${project.name}/${exp_tag}` (`models/last.ckpt`, `buffer.pkl`, `run_id`).

- **Resume:** same `exp_tag` with `trainer.load_checkpoint=true` (default). Transfer initialization is not reapplied.
- **Fresh run:** new `exp_tag`. Setting `trainer.load_checkpoint=false` alone does not reset W&B's `run_id`.
- **Offline logging:** `WANDB_MODE=offline`.

## License and attribution
Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Based in part on [NVIDIA/cudaqx PR #373](https://github.com/NVIDIA/cudaqx/pull/373). Preserve the notices and mark modified files when redistributing.

## Acknowledgments

A part of this work was performed for the Council for Science, Technology and Innovation (CSTI), Cross-ministerial Strategic Innovation Promotion Program (SIP), “Promoting the application of advanced quantum technology platforms to social issues” (funding agency: QST). The results presented in this work were obtained using the ABCI-Q of AIST G-QuAT.
RK would like to express gratitude to Kenji Sugisaki for insightful discussion.
