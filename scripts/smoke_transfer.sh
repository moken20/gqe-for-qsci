#!/usr/bin/env bash
set -euo pipefail

output_root="${1:?Usage: bash scripts/smoke_transfer.sh OUTPUT_ROOT [CUDA_Q_TARGET]}"
target="${2:-nvidia}"
export WANDB_MODE=offline

common=(
    molecule=h2 model=rotary_transformer
    model.hidden_size=16 model.layers=1 model.attention_heads=2 model.intermediate_size=32
    trainer.max_iters=2 trainer.checkpoint_every_n_iters=1 trainer.load_checkpoint=false
    trainer.num_samples=2 trainer.batch_size=2 trainer.buffer_size=2 trainer.warmup_size=2
    trainer.step_per_epoch=1 trainer.precision=32-true
    "sampler.target=$target" sampler.shots=512 qsci.max_dim=12 reproduction.enabled=true
)

python3 train.py "${common[@]}" ngates=2 "output=$output_root/source" exp_tag=source
source_checkpoint="$output_root/source/models/last.ckpt"
python3 train.py "${common[@]}" ngates=4 molecule.norbcas=3 \
    "transfer.source_checkpoint=$source_checkpoint" transfer.reuse_weights=false \
    "output=$output_root/scratch" exp_tag=scratch

for initialization in new_virtual_orbital_matching ranked_excitation_similarity random; do
    python3 train.py "${common[@]}" ngates=4 molecule.norbcas=3 \
        "transfer.source_checkpoint=$source_checkpoint" "transfer.initialization=$initialization" \
        "output=$output_root/$initialization" "exp_tag=$initialization"
done
