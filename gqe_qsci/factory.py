# ============================================================================ #
# Copyright (c) 2025 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #
# Modifications Copyright (c) 2026 Ryota Kemmoku
# Modified from the original file in NVIDIA CUDA-QX.
# Changes made: Add factory methods for model, molecule, logger,
# operator_pool, and qsci_pipeline construction.

import cudaq
from hydra.utils import instantiate
from omegaconf import OmegaConf

from gqe_qsci.gqe.loss import GRPOLoss, GSPOLoss
from gqe_qsci.gqe.operator_pool import PauliEvolutionPool, ExcitationPool
from gqe_qsci.gqe.pool_spec import build_pool_spec, validate_pool_spec, validate_resume_tokens
from gqe_qsci.gqe.sampler import Sampler
from gqe_qsci.qsci.pipeline import QSCIPipeline
from gqe_qsci.wandb_logger import Logger

class Factory:
    def __init__(self, source_pool_spec=None, resume_pool_spec=None):
        self.molecule = None
        self.estimator = None
        self.operator_pool = None
        self.source_pool_spec = source_pool_spec
        self.resume_pool_spec = resume_pool_spec
        self.pool_spec = None

    def create_model(self, cfg):
        vocab_size = self.create_operator_pool(cfg).get_vocab_size()
        print(f"Vocab size: {vocab_size}")
        cfg.vocab_size = vocab_size
        return instantiate(cfg.model, vocab_size=vocab_size, ngates=cfg.ngates)

    def create_temperature_scheduler(self, cfg):
        return instantiate(cfg.trainer.temperature_scheduler)
    
    def create_molecule(self, cfg):
        if self.molecule is not None:
            return self.molecule
        molecule = instantiate(cfg.molecule)
        self.molecule = molecule
        return molecule
    
    def create_wandb_logger(self, cfg):
        reference_keys = cfg.reference_keys
        molecule = self.create_molecule(cfg)
        reference_energies = {}
        for key in reference_keys:
            if key == "hf_energy":
                reference_energies[key] = molecule.hf.e_tot
            elif key == "R-CASCI":
                reference_energies[key] = molecule.compute_casci()
                print(f"CASCI Energy: {reference_energies[key]}")
            elif key == "R-CCSD":
                reference_energies[key] = molecule.compute_ccsd()
                print(f"CCSD Energy: {reference_energies[key]}")
        return Logger(reference_energies=reference_energies)
        
    def create_loss_fn(self, cfg):
        loss_fn_name = cfg.trainer.loss.type
        match loss_fn_name:
            case "grpo":
                assert cfg.trainer.batch_size == cfg.trainer.num_samples, "batch_size must be equal to num_samples for GRPO training"
                return GRPOLoss(
                    cfg.trainer.loss.clip_grpo_low,
                    cfg.trainer.loss.clip_grpo_high,
                    nll_topk=cfg.trainer.loss.get("nll_topk", 3),
                )
            case "gspo":
                assert cfg.trainer.batch_size == cfg.trainer.num_samples, "batch_size must be equal to num_samples for GSPO training"
                return GSPOLoss(cfg.trainer.loss.clip_gspo_low, cfg.trainer.loss.clip_gspo_high)
            case _:
                raise ValueError(f"Unknown loss function name: {loss_fn_name}")
    
    def create_operator_pool(self, cfg):
        if self.operator_pool is not None:
            return self.operator_pool
        molecule = self.create_molecule(cfg)
        match cfg.operator_pool.spec:
            case "pauli_evolution":
                settings = OmegaConf.to_container(cfg.operator_pool, resolve=True)
                previous_spec = self.source_pool_spec or self.resume_pool_spec
                if previous_spec is not None:
                    validate_pool_spec(
                        previous_spec, molecule, settings, expanding=self.source_pool_spec is not None
                    )
                operator_pool = PauliEvolutionPool(
                    molecule,
                    params=cfg.operator_pool.params,
                    threshold=cfg.operator_pool.ccsd_threshold,
                    remove_z_ladder=cfg.operator_pool.remove_z_ladder,
                    only_use_first_pauli=cfg.operator_pool.only_use_first_pauli,
                    source_tokens=None if previous_spec is None else previous_spec["tokens"],
                )
                if self.resume_pool_spec is not None:
                    validate_resume_tokens(self.resume_pool_spec["tokens"], operator_pool.tokens)
                self.pool_spec = build_pool_spec(molecule, settings, operator_pool.tokens)
            case "excitation":
                if self.source_pool_spec is not None or self.resume_pool_spec is not None:
                    raise ValueError("Checkpoint vocabulary requires a Pauli evolution pool")
                operator_pool = ExcitationPool(molecule, params=cfg.operator_pool.params, threshold=cfg.operator_pool.ccsd_threshold)
            case _:
                raise ValueError(f"Unknown operator pool specification: {cfg.operator_pool.spec}")
        self.operator_pool = operator_pool
        return operator_pool
    
    def create_qsci_pipeline(self, cfg):
        if cfg.qsci.max_dim is None or cfg.qsci.max_dim < 1:
            raise ValueError("Set qsci.max_dim to a positive determinant budget")
        target = cfg.sampler.get("target")
        if target is not None:
            cudaq.set_target(target)
        cudaq.set_random_seed(cfg.trainer.seed)
        cudaqTarget = cudaq.get_target()
        numQPUs = cudaqTarget.num_qpus()
        molecule = self.create_molecule(cfg)
        operator_pool = self.create_operator_pool(cfg)
        sampler = Sampler(operator_pool, mpi=cfg.sampler.mpi, numQPUs=numQPUs, shots_count=cfg.sampler.shots)
        return QSCIPipeline(
            molecule, operator_pool, sampler,
            max_dim=cfg.qsci.max_dim,
            enlarge_method=cfg.qsci.enlarge_method,
            max_cycle=cfg.qsci.max_cycle,
            eigsh_kwargs=cfg.qsci.eigsh_kwargs,
        )