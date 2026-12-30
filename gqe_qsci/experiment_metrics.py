from dataclasses import asdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_iteration_metrics(output, iteration, config, result, best, casci_energy, *, warmup_circuits=0):
    directory = Path(output) / "iterations"
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "iteration": iteration,
        "seed": config.trainer.seed,
        "planned_iterations": config.trainer.max_iters,
        "shots_per_circuit": config.sampler.shots,
        "warmup_circuits": warmup_circuits,
        "circuit_length": config.ngates,
        "subspace_limit": config.qsci.max_dim,
        "vocabulary_size": config.vocab_size,
        "expected_vocabulary_size": config.reproduction.expected_pool_size,
        "casci_energy": float(casci_energy),
        "samples": [asdict(sample) for sample in result.samples],
        "local_refined": asdict(result.local_refined),
        "global_refined": asdict(result.global_refined),
        "best": {name: asdict(sample) for name, sample in best.items()},
    }
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
        filename = Path(temporary.name)
        try:
            json.dump(record, temporary, allow_nan=False)
            temporary.close()
            filename.replace(directory / f"{iteration:06d}.json")
        finally:
            filename.unlink(missing_ok=True)
