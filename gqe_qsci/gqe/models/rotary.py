from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from gqe_qsci.gqe.models.gpt2 import CausalLanguageModelPolicy
from gqe_qsci.gqe.models.policy import Policy


class RotaryTransformerPolicy(CausalLanguageModelPolicy, GPTNeoXForCausalLM, Policy):
    def __init__(
        self, vocab_size, ngates, repetition_penalty=1.2, max_positions=801,
        hidden_size=768, layers=12, attention_heads=12, intermediate_size=3072,
    ):
        if ngates + 1 > max_positions:
            raise ValueError(f"{ngates} operators and the start token exceed {max_positions} positions")
        super().__init__(GPTNeoXConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=layers,
            num_attention_heads=attention_heads,
            intermediate_size=intermediate_size,
            max_position_embeddings=max_positions,
            rotary_pct=1.0,
            tie_word_embeddings=True,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            bos_token_id=0,
            eos_token_id=None,
        ))
        self.repetition_penalty = repetition_penalty
        self._tril_cache = {}

    def transfer_architecture(self):
        return {
            "model_type": self.config.model_type,
            "hidden_size": self.config.hidden_size,
            "layers": self.config.num_hidden_layers,
            "attention_heads": self.config.num_attention_heads,
            "intermediate_size": self.config.intermediate_size,
            "max_positions": self.config.max_position_embeddings,
            "repetition_penalty": self.repetition_penalty,
        }
