import os
import functools

import torch
import hydra, wandb
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint

from gqe_qsci.train_pipeline import TrainPipeline
from gqe_qsci.factory import Factory
from gqe_qsci.gqe.transfer import initialize_transferred_policy, resolve_orbital_energy_scale

torch.load = functools.partial(torch.load, weights_only=False)

os.environ["OMP_NUM_THREADS"] = "1"
torch.set_float32_matmul_precision("medium")


def setup_callbacks(cfg):
    callbacks = [
        ModelCheckpoint(
            dirpath=f"{cfg.output}/models",
            filename="{epoch:02d}",
            save_top_k=1,
            monitor="epoch",
            mode="max",
            save_last=True,
            every_n_epochs=cfg.trainer.checkpoint_every_n_iters,
            enable_version_counter=False
        ),
    ]
    return callbacks


def get_checkpoint_path(cfg):
    if not cfg.trainer.load_checkpoint:
        print("No checkpoint loading requested. Training from scratch.")
        return None
    path = f"{cfg.output}/models/last.ckpt"
    if os.path.exists(path):
        print(f"Loading checkpoint from {path}")
        return path
    print(f"Checkpoint {path} does not exist. Training from scratch.")
    return None

def setup_logger(cfg):
    save_dir = cfg.output
    run_id_file = os.path.join(save_dir, "run_id")
    run_id = None
    if os.path.exists(run_id_file):
        with open(run_id_file, "r") as f:
            run_id = f.read().strip()
        print(f"Resuming training from run_id: {run_id}")
    logger = WandbLogger(
        project=cfg.wandb.project,
        settings=wandb.Settings(init_timeout=300),
        config=OmegaConf.to_container(
                cfg, resolve=True, throw_on_missing=True
            ),
        save_dir=save_dir,
        name=cfg.wandb.name,
        id=run_id if run_id is not None else None,
        resume='allow'
    )
    if not os.path.exists(run_id_file): 
        run_id = logger.experiment.id
        with open(run_id_file, "w") as f:
            f.write(str(run_id))

    return logger


def train(cfg):
    seed_everything(cfg.trainer.seed)
    resume_path = get_checkpoint_path(cfg)
    transfer = cfg.get("transfer")
    source_path = transfer.source_checkpoint if transfer else None
    energy_scale = (
        resolve_orbital_energy_scale(transfer.initialization, transfer.orbital_energy_scale)
        if source_path and transfer.reuse_weights else None
    )
    requested_transfer = (
        {
            "checkpoint": hydra.utils.to_absolute_path(source_path),
            "initialization": transfer.initialization if transfer.reuse_weights else None,
            "orbital_energy_scale": energy_scale,
        }
        if source_path else None
    )
    source_checkpoint = None
    source_metadata = None
    resume_metadata = {}
    if resume_path:
        resume_metadata = torch.load(resume_path, map_location="cpu").get("active_space_transfer", {})
        if requested_transfer is not None and requested_transfer != resume_metadata.get("origin"):
            raise ValueError("Existing checkpoint uses a different initialization; use a different exp_tag")
    elif source_path:
        source_checkpoint = torch.load(requested_transfer["checkpoint"], map_location="cpu")
        source_metadata = source_checkpoint.get("active_space_transfer")
        if not source_metadata:
            raise ValueError("Source checkpoint must contain a rotary policy and its Pauli pool specification")
    factory = Factory(
        source_pool_spec=source_metadata["operator_pool"] if source_metadata else None,
        resume_pool_spec=resume_metadata.get("operator_pool"),
    )
    training = TrainPipeline(factory, cfg)
    training.transfer_origin = resume_metadata.get("origin") if resume_path else requested_transfer
    if source_metadata is not None and transfer.reuse_weights:
        molecule = factory.molecule
        fallback_count = initialize_transferred_policy(
            training.model, source_checkpoint, factory.pool_spec, molecule.hf.mo_energy[molecule.active_indices],
            initialization=transfer.initialization, seed=cfg.trainer.seed,
            orbital_energy_scale=energy_scale,
        )
        print(f"Transfer initialized with {transfer.initialization}; fallback rows: {fallback_count}")
    del source_checkpoint
    if resume_metadata and (
        not hasattr(training.model, "transfer_architecture")
        or training.model.transfer_architecture() != resume_metadata["architecture"]
    ):
        raise ValueError("Policy architecture differs from the resume checkpoint")
    callbacks = setup_callbacks(cfg)
    logger = setup_logger(cfg)
    training.set_seed(cfg.trainer.seed)
    trainer = Trainer(
        logger=logger if logger is not None else False,
        callbacks=callbacks,
        max_epochs=cfg.trainer.max_iters,
        deterministic=True, 
        reload_dataloaders_every_n_epochs=1,
        precision=cfg.trainer.get("precision", "16-mixed"),
        devices=1,
        log_every_n_steps=10
    )
    trainer.fit(training, ckpt_path=resume_path)

@hydra.main(version_base="1.3", config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()