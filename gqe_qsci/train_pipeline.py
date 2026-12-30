# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: add refinement post-processing and Weights & Biases logging.


import torch
import numpy as np
from torch.utils.data import DataLoader
import random
import pytorch_lightning as pl

from gqe_qsci.gqe.buffer import ReplayBuffer, BufferDataset
from gqe_qsci.gqe.models.rotary import RotaryTransformerPolicy
from gqe_qsci.qsci.schema import QSCISampleResult
from gqe_qsci.qsci.pipeline import as_scivector
from gqe_qsci.experiment_metrics import write_iteration_metrics


class TrainPipeline(pl.LightningModule):
    def __init__(self, factory, config):
        super().__init__()
        self.config = config
        self.factory = factory
        self.loss_fn = self.factory.create_loss_fn(config)
        self.qsci_pipeline = self.factory.create_qsci_pipeline(config)
        self.model = self.factory.create_model(config)
        self.scheduler = self.factory.create_temperature_scheduler(self.config)
        self.metric_logger = self.factory.create_wandb_logger(config)
        self.warmup_size = config.trainer.warmup_size
        self.ngates = config.ngates
        self.num_samples = config.trainer.num_samples
        self.best_sample: QSCISampleResult | None = None
        self.best_local_refined: QSCISampleResult | None = None
        self.best_global_refined: QSCISampleResult | None = None
        self.buffer = ReplayBuffer(size=config.trainer.buffer_size)
        reproduction = config.get("reproduction", {})
        self.reproduction = reproduction.get("enabled", False)
        self.separate_warmup = self.reproduction and not reproduction.get("reuse_warmup_rollout", True)
        self.pending_rollout = None
        self.warmup_circuits = 0
        self.iteration_result = None
        self.transfer_origin = None
        if self.reproduction and (self.warmup_size != self.num_samples or self.buffer.size != self.num_samples):
            raise ValueError("Reproduction runs require one batch in warmup and in the replay buffer")

    def on_fit_start(self):
        run = self.logger.experiment
        run.define_metric("epoch")
        run.define_metric("*", step_metric="epoch")
        while len(self.buffer) < self.warmup_size:
            warmup_result = self.collect_rollout(log=False, advance_temperature=not self.separate_warmup)
            if self.separate_warmup:
                # The first epoch replaces this whole batch, but the samples
                # still contribute to refinement, best-so-far and shot cost.
                self.warmup_circuits += len(warmup_result.samples)
            elif self.reproduction:
                self.pending_rollout = warmup_result
        super().on_fit_start()

    def on_train_epoch_start(self):
        qsci_result = self.pending_rollout or self.collect_rollout(log=True)
        self.pending_rollout = None
        self.iteration_result = qsci_result
        log_inputs = [
            {"result": qsci_result, "prefix": "GQE-optimized"},
            {"result": self.best_sample, "prefix": "GQE-optimized(best_so_far)"},
        ]
        if self.best_local_refined is not None:
            log_inputs.append({"result": self.best_local_refined, "prefix": "Local-refined(best_so_far)"})
        if self.best_global_refined is not None:
            log_inputs.append({"result": self.best_global_refined, "prefix": "Global-refined(best_so_far)"})
        self.metric_logger.log_result(self, log_inputs)
        super().on_train_epoch_start()
    
    def on_train_epoch_end(self):
        if self.reproduction:
            write_iteration_metrics(
                self.config.output, self.current_epoch + 1, self.config, self.iteration_result,
                {
                    "circuit": self.best_sample,
                    "local": self.best_local_refined,
                    "global": self.best_global_refined,
                },
                self.metric_logger.reference_energies["R-CASCI"],
                warmup_circuits=self.warmup_circuits,
            )
            self.warmup_circuits = 0
        super().on_train_epoch_end()

    def collect_rollout(self, log=False, *, advance_temperature=True):
        inverse_temperature = self.scheduler.get_inverse_temperature()
        state = {
            "idx": torch.zeros(
                (self.config.trainer.num_samples, 1),
                dtype=torch.long,
                device=self.device,
            )
        }
        with torch.no_grad():
            for _ in range(self.ngates):
                next_tokens = self.model.act(state, inverse_temperature)
                state = self.update_state(state, next_tokens)

            qsci_result = self.qsci_pipeline.process(state)
            energies = torch.tensor(qsci_result.energies, device=self.device)
            
            # log-probs under the behavior policy at rollout time
            old_log_probs = self.model.log_prob(state["idx"], inverse_temperature)
            for seq, energy, olp in zip(state["idx"], energies, old_log_probs):
                self.buffer.push(
                    seq.detach().cpu(),
                    energy.detach().cpu(),
                    olp.detach().cpu(),
                    inverse_temperature,
                )
            if self.best_sample is None or energies.min() < self.best_sample.energy:
                self.best_sample = qsci_result.best_sample
            if self.best_local_refined is None or qsci_result.local_refined.energy < self.best_local_refined.energy:
                self.best_local_refined = qsci_result.local_refined
            if self.best_global_refined is None or qsci_result.global_refined.energy < self.best_global_refined.energy:
                self.best_global_refined = qsci_result.global_refined

        if advance_temperature:
            self.scheduler.update(energies=energies)
        return qsci_result


    def training_step(self, batch, _):
        for k, v in batch.items():
            if torch.is_tensor(v):
                batch[k] = v.to(self.device)
        inverse_temperatures = batch["inverse_temperature"]
        full_log_probs = self.model.log_prob(batch["idx"], inverse_temperatures)
        gate_seqs = batch["idx"][:, 1:]
        energies = batch["energy"]
        context = {
            "old_log_probs": batch["old_log_probs"],
            "energies": energies,
            "gate_seqs": gate_seqs,
        }
        loss = self.loss_fn(full_log_probs, context)
        self.log("trainer/loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True)
        self.log(
            "trainer/inv temperature",
            inverse_temperatures.float().mean(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            logger=True,
        )
        return loss

    def update_state(self, state, next_token):
        state["idx"] = torch.cat((state["idx"], next_token.unsqueeze(1)), dim=1)
        return state

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.config.trainer.optimizer.lr)
    
    def train_dataloader(self):
        return DataLoader(
            BufferDataset(self.buffer, self.config.trainer.step_per_epoch),
            batch_size=self.config.trainer.batch_size,
            shuffle=False,
        )

    def configure_optimizers(self):
        base_lr = self.config.trainer.optimizer.lr
        weight_decay = self.config.trainer.optimizer.weight_decay
        optimizer_class = getattr(torch.optim, self.config.trainer.optimizer.cls)
        optimizer = optimizer_class(
            self.model.parameters(), lr=base_lr, weight_decay=weight_decay
        )
        return {"optimizer": optimizer}

    def on_save_checkpoint(self, checkpoint):
        if isinstance(self.model, RotaryTransformerPolicy) and self.factory.pool_spec is not None:
            checkpoint["active_space_transfer"] = {
                "architecture": self.model.transfer_architecture(),
                "operator_pool": self.factory.pool_spec,
                "origin": self.transfer_origin,
            }
        scistate = self.qsci_pipeline.global_refined_scistates
        scistate_data = {
            "coeffs": np.asarray(scistate),
            "strs": getattr(scistate, "_strs", None)
        }
        checkpoint["extra_info"] = {
            "inverse_temperature": self.scheduler.get_inverse_temperature(),
            "temperature_scheduler": self.scheduler.state_dict(),
            "best_sample": self.best_sample,
            "best_local_refined": self.best_local_refined,
            "best_global_refined": self.best_global_refined,
            "global_refined_scistates": scistate_data,
        }
        self.buffer.save(f"{self.config.output}/buffer.pkl")

    def on_load_checkpoint(self, checkpoint):
        extra_info = checkpoint.get("extra_info", {})
        if "temperature_scheduler" in extra_info:
            self.scheduler.load_state_dict(extra_info["temperature_scheduler"])
        elif "inverse_temperature" in extra_info:
            self.scheduler.load_state_dict({"inverse_temperature": extra_info["inverse_temperature"]})
        if "best_sample" in extra_info:
            self.best_sample = extra_info["best_sample"]
        if "best_local_refined" in extra_info:
            self.best_local_refined = extra_info["best_local_refined"]
        if "best_global_refined" in extra_info:
            self.best_global_refined = extra_info["best_global_refined"]
        if "global_refined_scistates" in extra_info:
            data = extra_info["global_refined_scistates"]
            if data["strs"] is not None:
                self.qsci_pipeline.global_refined_scistates = as_scivector(data["coeffs"], data["strs"])
        self.buffer.load(f"{self.config.output}/buffer.pkl")

    def set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            # Ensure deterministic behavior
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False