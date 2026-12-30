from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gqe_qsci.experiment_metrics import write_iteration_metrics
from gqe_qsci.qsci.schema import QSCIResult, QSCISampleResult
from gqe_qsci.wandb_logger import extract_metrics
from scripts.summarize_runs import main, summarize


class ExperimentMetricsTest(unittest.TestCase):
    def test_subspace_max_is_largest_sample_not_smallest(self):
        first = QSCISampleResult((0, 1), -4.1, 9, 6, 4, 3, 5)
        larger = QSCISampleResult((0, 2), -4.0, 12, 8, 7, 3, 5)
        result = QSCIResult((first, larger), first, first)
        self.assertEqual(extract_metrics(result, prefix="GQE-optimized")["GQE-optimized/subspace_dim/max"], 7)

    def test_reads_checkpoint_sample_without_rotation_count(self):
        sample = object.__new__(QSCISampleResult)
        sample.__setstate__([(0, 1), -4.0, 3, 3, 3, 4, 6])
        self.assertEqual(sample.energy, -4.0)
        self.assertIsNone(sample.rotation_count)

    def test_aggregation_counts_only_recorded_shots_and_rejects_missing_runs(self):
        config = SimpleNamespace(
            trainer=SimpleNamespace(seed=1, max_iters=2),
            sampler=SimpleNamespace(shots=100),
            ngates=2, qsci=SimpleNamespace(max_dim=5), vocab_size=10,
        )
        with TemporaryDirectory() as output:
            directories = [Path(output) / name for name in ("seed-1", "seed-2")]
            for seed, directory in enumerate(directories, start=1):
                config.trainer.seed = seed
                config.vocab_size = 10 + seed
                for iteration in (1, 2):
                    sample = QSCISampleResult((0, 1, 2), -4 + 0.1 * (seed - iteration), 3, 3, 3, 4, 6)
                    result = QSCIResult((sample, sample), sample, sample)
                    write_iteration_metrics(
                        directory, iteration, config, result,
                        {"circuit": sample, "local": sample, "global": sample}, -4.5,
                    )
            legacy_path = directories[0] / "iterations" / "000001.json"
            legacy_record = json.loads(legacy_path.read_text(encoding="utf-8"))
            self.assertEqual(legacy_record["vocabulary_size"], 11)
            self.assertNotIn("expected_vocabulary_size", legacy_record)
            legacy_record["expected_vocabulary_size"] = 10
            legacy_path.write_text(json.dumps(legacy_record), encoding="utf-8")
            output_csv, warnings = StringIO(), StringIO()
            with patch("sys.argv", ["summarize_runs.py", *map(str, directories)]):
                with redirect_stdout(output_csv), redirect_stderr(warnings):
                    main()
            self.assertIn("global_mean_error_ha", output_csv.getvalue())
            self.assertEqual(warnings.getvalue(), "")

            first, final = summarize(directories)
            self.assertEqual(first["total_shots_per_run"], 200)
            self.assertEqual(final["total_shots_per_run"], 400)
            self.assertAlmostEqual(final["global_mean_error_ha"], 0.45)
            self.assertAlmostEqual(final["global_std_error_ha"], 0.1 / 2**0.5)
            for directory in directories:
                # Replace only the first iteration, with one additional warmup batch.
                config.trainer.seed = int(directory.name[-1])
                write_iteration_metrics(
                    directory, 1, config, result,
                    {"circuit": sample, "local": sample, "global": sample}, -4.5,
                    warmup_circuits=2,
                )
            first, final = summarize(directories)
            self.assertEqual(first["total_shots_per_run"], 400)
            self.assertEqual(final["total_shots_per_run"], 600)
            (directories[0] / "iterations" / "000002.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing or extra"):
                list(summarize(directories))
