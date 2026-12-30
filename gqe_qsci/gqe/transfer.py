from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from math import exp, isfinite

import torch


@dataclass(frozen=True)
class Excitation:
    occupied: tuple[int, ...]
    virtual: tuple[int, ...]
    spin_pattern: tuple[int, ...]

    @classmethod
    def from_token(cls, token, occupied_orbitals):
        indices = token["excitation"]
        if indices is None:
            return None
        occupied = tuple(sorted(index for index in indices if index // 2 < occupied_orbitals))
        virtual = tuple(sorted(index for index in indices if index // 2 >= occupied_orbitals))
        if len(occupied) != len(virtual) or len(occupied) not in (1, 2):
            raise ValueError(f"Expected a single or double excitation, got {indices}")
        return cls(occupied, virtual, tuple(index % 2 for index in indices))


def new_virtual_orbital_scores(target, candidates, source_orbitals, energies, energy_scale):
    retained = Counter(index for index in target.virtual if index // 2 < source_orbitals)
    added = tuple(index for index in target.virtual if index // 2 >= source_orbitals)
    if not added:
        return []
    scores = []
    for token_id, source in candidates:
        if source.occupied != target.occupied or len(source.virtual) != len(target.virtual):
            continue
        virtual = Counter(source.virtual)
        if any(virtual[index] < count for index, count in retained.items()):
            continue
        replacements = tuple((virtual - retained).elements())
        mismatches = [
            sum(abs(energies[new // 2] - energies[old // 2]) for new, old in zip(added, order))
            for order in permutations(replacements)
            if all(new % 2 == old % 2 for new, old in zip(added, order))
        ]
        if mismatches:
            scores.append((token_id, -min(mismatches) / energy_scale))
    return scores


def ranked_excitation_scores(target, candidates, energies, energy_scale):
    scores = []
    for token_id, source in candidates:
        if source.spin_pattern != target.spin_pattern:
            continue
        occupied_overlap = len({index // 2 for index in source.occupied}
                               & {index // 2 for index in target.occupied})
        remaining = [index // 2 for index in source.virtual]
        virtual_similarity = 0.0
        for index in target.virtual:
            orbital = index // 2
            nearest = min(remaining, key=lambda old: abs(energies[orbital] - energies[old]))
            remaining.remove(nearest)
            virtual_similarity += exp(-abs(energies[orbital] - energies[nearest]) / energy_scale)
        scores.append((token_id, occupied_overlap + virtual_similarity))
    return sorted(scores, key=lambda candidate: -candidate[1])[:5]


def initialize_new_embeddings(
    source_embeddings, source_tokens, new_tokens, energies, occupied_orbitals,
    source_orbitals, *, initialization="new_virtual_orbital_matching", seed=0,
    orbital_energy_scale=1.0, random_std=0.02,
):
    if initialization not in ("new_virtual_orbital_matching", "ranked_excitation_similarity", "random"):
        raise ValueError(f"Unknown transfer initialization: {initialization}")
    if not isfinite(orbital_energy_scale) or orbital_energy_scale <= 0:
        raise ValueError("orbital_energy_scale must be positive and finite")
    generator = torch.Generator(device=source_embeddings.device).manual_seed(seed)
    rows = source_embeddings.new_empty((len(new_tokens), source_embeddings.shape[1]))
    rows.normal_(std=random_std, generator=generator)
    if initialization == "random":
        return rows, 0

    candidates = [
        (token_id, Excitation.from_token(token, occupied_orbitals))
        for token_id, token in enumerate(source_tokens) if token["excitation"] is not None
    ]
    fallback_count = 0
    for row, token in enumerate(new_tokens):
        target = Excitation.from_token(token, occupied_orbitals)
        if initialization == "new_virtual_orbital_matching":
            scores = new_virtual_orbital_scores(target, candidates, source_orbitals, energies, orbital_energy_scale)
        else:
            scores = ranked_excitation_scores(target, candidates, energies, orbital_energy_scale)
        if scores:
            ids, logits = zip(*scores)
            weights = torch.as_tensor(logits, device=rows.device, dtype=torch.float64).softmax(dim=0)
            rows[row] = (weights[:, None] * source_embeddings[list(ids)]).sum(dim=0).to(rows.dtype)
        elif initialization == "ranked_excitation_similarity" and candidates:
            rows[row] = source_embeddings[[token_id for token_id, _ in candidates]].mean(dim=0)
        else:
            fallback_count += 1
    return rows, fallback_count


@torch.no_grad()
def initialize_transferred_policy(model, checkpoint, target_pool, orbital_energies, **options):
    metadata = checkpoint["active_space_transfer"]
    if not hasattr(model, "transfer_architecture") or model.transfer_architecture() != metadata["architecture"]:
        raise ValueError("Source and target must use the same rotary policy architecture")

    source_pool = metadata["operator_pool"]
    source_tokens = source_pool["tokens"]
    target_tokens = target_pool["tokens"]
    source_size = len(source_tokens)
    for source, target in zip(source_tokens, target_tokens[:source_size], strict=True):
        if any(source[key] != target[key] for key in ("excitation", "pauli", "parameter")):
            raise ValueError("Target vocabulary does not start with the source tokens")

    source_state = {
        name.removeprefix("model."): tensor
        for name, tensor in checkpoint["state_dict"].items() if name.startswith("model.")
    }
    target_state = model.state_dict()
    if source_state.keys() != target_state.keys():
        raise ValueError("Source and target policy parameters differ")
    input_embedding, output_embedding = "gpt_neox.embed_in.weight", "embed_out.weight"
    source_embeddings = source_state[input_embedding]
    if source_embeddings.shape[0] != source_size or not torch.equal(source_embeddings, source_state[output_embedding]):
        raise ValueError("Source embeddings do not match the saved vocabulary or are not tied")
    if target_state[input_embedding].shape[0] != len(target_tokens):
        raise ValueError("Target embeddings do not match the target vocabulary")
    for name in target_state.keys() - {input_embedding, output_embedding}:
        if source_state[name].shape != target_state[name].shape:
            raise ValueError(f"Shape mismatch for policy parameter {name}")

    new_rows, fallback_count = initialize_new_embeddings(
        source_embeddings, source_tokens, target_tokens[source_size:], orbital_energies,
        occupied_orbitals=source_pool["orbitals"]["electrons"][0],
        source_orbitals=len(source_pool["orbitals"]["indices"]),
        random_std=model.config.initializer_range, **options,
    )
    expanded_embeddings = torch.cat((source_embeddings, new_rows))
    source_state[input_embedding] = source_state[output_embedding] = expanded_embeddings
    model.load_state_dict(source_state, strict=True)
    return fallback_count
