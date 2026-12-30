from collections import deque
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch

from omegaconf import OmegaConf
import torch

from gqe_qsci.gqe.buffer import ReplayBuffer
from gqe_qsci.gqe.models.gpt2 import CausalLanguageModelPolicy
from gqe_qsci.gqe.models.rotary import RotaryTransformerPolicy
from gqe_qsci.gqe.scheduler import CosineScheduler, DefaultScheduler
from gqe_qsci.train_pipeline import TrainPipeline


class ReplayTemperatureTest(unittest.TestCase):
    def test_separate_warmup_contributes_to_best_but_not_first_replay_batch(self):
        factory = Mock(pool_spec=None)
        factory.create_model.return_value = RotaryTransformerPolicy(
            4, 2, hidden_size=16, layers=1, attention_heads=2,
            intermediate_size=32, max_positions=8,
        )
        factory.create_temperature_scheduler.return_value = DefaultScheduler(start=0.5, delta=1.5)
        warmup = SimpleNamespace(energy=-2.0)
        first = SimpleNamespace(energy=-1.0)
        factory.create_qsci_pipeline.return_value.process.side_effect = [
            SimpleNamespace(energies=[best.energy, -0.5], best_sample=best,
                            local_refined=best, global_refined=best, samples=[best, best])
            for best in (warmup, first)
        ]
        config = OmegaConf.create({
            "ngates": 2,
            "reproduction": {"enabled": True, "reuse_warmup_rollout": False},
            "trainer": {"num_samples": 2, "batch_size": 2, "buffer_size": 2,
                        "warmup_size": 2, "step_per_epoch": 10},
        })
        trainer = TrainPipeline(factory, config)
        with patch.object(TrainPipeline, "logger", new_callable=PropertyMock):
            trainer.on_fit_start()
            self.assertEqual(trainer.scheduler.get_inverse_temperature(), 0.5)
            self.assertEqual(trainer.warmup_circuits, 2)
            trainer.on_train_epoch_start()
        self.assertIs(trainer.best_sample, warmup)
        self.assertIs(trainer.iteration_result.best_sample, first)
        self.assertEqual(trainer.scheduler.get_inverse_temperature(), 2.0)
        batches = list(trainer.train_dataloader())
        self.assertEqual(len(batches), 10)
        for batch in batches:
            self.assertEqual(batch["energy"].tolist(), [-1.0, -0.5])
            self.assertEqual(batch["inverse_temperature"].tolist(), [0.5, 0.5])

    def test_training_uses_each_rollouts_temperature_after_checkpoint_reload(self):
        torch.manual_seed(4)
        model = RotaryTransformerPolicy(
            4, 2, hidden_size=16, layers=1, attention_heads=2,
            intermediate_size=32, max_positions=8,
        )
        sample = SimpleNamespace(energy=-1.0)
        factory = Mock(pool_spec=None)
        factory.create_model.return_value = model
        factory.create_loss_fn.return_value.side_effect = lambda log_probs, _: -log_probs.mean()
        pipeline = factory.create_qsci_pipeline.return_value
        pipeline.process.return_value = SimpleNamespace(
            energies=[-1.0, -0.5], best_sample=sample, local_refined=sample, global_refined=sample,
        )
        pipeline.global_refined_scistates = None
        with TemporaryDirectory() as output:
            config = OmegaConf.create({
                "output": output, "ngates": 2,
                "trainer": {"num_samples": 2, "batch_size": 4, "buffer_size": 4,
                            "warmup_size": 2, "step_per_epoch": 1},
            })
            factory.create_temperature_scheduler.return_value = DefaultScheduler(start=0.5, delta=1.5)
            trainer = TrainPipeline(factory, config)
            with patch.object(model, "act", wraps=model.act) as act:
                trainer.collect_rollout()
                trainer.collect_rollout()
            self.assertEqual([call.args[1] for call in act.call_args_list], [0.5, 0.5, 2.0, 2.0])
            checkpoint = {}
            trainer.on_save_checkpoint(checkpoint)

            factory.create_temperature_scheduler.return_value = DefaultScheduler(start=0.5, delta=1.5)
            resumed = TrainPipeline(factory, config)
            resumed.on_load_checkpoint(checkpoint)
            self.assertEqual(resumed.scheduler.get_inverse_temperature(), 3.5)
            batch = next(iter(resumed.train_dataloader()))
            self.assertEqual(batch["inverse_temperature"].tolist(), [0.5, 0.5, 2.0, 2.0])
            with patch.object(resumed, "log"):
                loss = resumed.training_step(batch, 0)
                loss.backward()

            current, context = resumed.loss_fn.call_args.args
            ratio = (current - context["old_log_probs"]).exp()
            torch.testing.assert_close(ratio, torch.ones_like(ratio))
            wrong = model.log_prob(batch["idx"], resumed.scheduler.get_inverse_temperature())
            self.assertFalse(torch.allclose(wrong, context["old_log_probs"]))

    def test_mixed_precision_scales_scalar_and_batched_temperatures_identically(self):
        scale = CausalLanguageModelPolicy._scale_policy_logits
        logits = torch.tensor([[[2.0, -3.0]], [[4.0, -1.0]]], dtype=torch.float16)
        temperatures = [0.12345, 0.67891]
        batched = scale(logits, torch.tensor(temperatures, dtype=torch.float64))
        scalar = torch.cat([scale(row[None], temperature) for row, temperature in zip(logits, temperatures)])
        self.assertEqual(batched.dtype, torch.float32)
        torch.testing.assert_close(batched, scalar, rtol=0, atol=0)

    def test_legacy_replay_samples_are_discarded(self):
        with TemporaryDirectory() as output:
            path = Path(output) / "buffer.pkl"
            with path.open("wb") as stream:
                pickle.dump(deque([(torch.tensor([0, 1]), torch.tensor(-1.), torch.tensor([-0.5]))]), stream)
            buffer = ReplayBuffer(size=4)
            with self.assertLogs("gqe_qsci.gqe.buffer", level="WARNING"):
                buffer.load(path)
            self.assertEqual(len(buffer), 0)

    def test_cosine_scheduler_resumes_at_the_next_step(self):
        original = CosineScheduler(minimum=0.5, maximum=3.0, frequency=8)
        original.update()
        original.update()
        resumed = CosineScheduler(minimum=0.5, maximum=3.0, frequency=8)
        resumed.load_state_dict(original.state_dict())
        original.update()
        resumed.update()
        self.assertEqual(resumed.get_inverse_temperature(), original.get_inverse_temperature())
