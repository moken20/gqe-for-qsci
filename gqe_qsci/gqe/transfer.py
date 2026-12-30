from dataclasses import dataclass
from itertools import permutations
from math import exp, isfinite

import torch

from gqe_qsci.gqe.pool_spec import token_key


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


def new_virtual_orbital_weights(target, candidates, occupied_orbitals, source_orbitals, energies, energy_scale):
    retained = frozenset(index for index in target.virtual if index // 2 < source_orbitals)
    added = tuple(index for index in target.virtual if index // 2 >= source_orbitals)
    if not added:
        return []
    added_spatial_count = len({index // 2 for index in added})
    weights = []
    for token_id, source in candidates:
        if source.occupied != target.occupied or len(source.virtual) != len(target.virtual):
            continue
        virtual = frozenset(source.virtual)
        if not retained <= virtual:
            continue
        replacements = tuple(sorted(virtual - retained))
        if len(replacements) != len(added) or any(
            not occupied_orbitals <= index // 2 < source_orbitals for index in replacements
        ):
            continue
        if len({index // 2 for index in replacements}) != added_spatial_count:
            continue
        mismatches = [
            sum(abs(float(energies[new // 2]) - float(energies[old // 2])) for new, old in zip(added, order))
            for order in permutations(replacements)
            if all(new % 2 == old % 2 for new, old in zip(added, order))
        ]
        if mismatches:
            weights.append((token_id, exp(-min(mismatches) / energy_scale)))
    return weights


def _rescale_to_norm(embedding, target_norm):
    norm = float(embedding.detach().float().norm())
    return embedding if norm < 1e-12 else embedding * (float(target_norm) / norm)


def _initialize_t2(source_embeddings, source_tokens, new_tokens, candidates, energies,
                   occupied_orbitals, source_orbitals, energy_scale):
    # Match the original T2 surgery: compute in float32 even for checkpoints
    # stored in another dtype. Vocabulary row zero is the identity.
    embeddings = source_embeddings.float()
    excitation_rows = embeddings[1:] if len(source_tokens) > 1 else embeddings
    fallback = _rescale_to_norm(excitation_rows.mean(dim=0), excitation_rows.norm(dim=1).mean())
    rows = []
    fallback_count = 0
    for token in new_tokens:
        target = Excitation.from_token(token, occupied_orbitals)
        weights = [] if target is None else new_virtual_orbital_weights(
            target, ((i, source) for i, source in candidates
                     if source_tokens[i]["parameter"] == token["parameter"]),
            occupied_orbitals, source_orbitals, energies, energy_scale,
        )
        total = sum(weight for _, weight in weights)
        if not total:
            rows.append(fallback)
            fallback_count += 1
            continue
        alphas = [(i, weight / total) for i, weight in weights]
        embedding = sum(alpha * embeddings[i] for i, alpha in alphas)
        target_norm = sum(alpha * embeddings[i].norm() for i, alpha in alphas)
        rows.append(_rescale_to_norm(embedding, target_norm))
    return torch.stack(rows), fallback_count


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


def resolve_orbital_energy_scale(initialization, orbital_energy_scale):
    if orbital_energy_scale is None:
        return 0.05 if initialization == "new_virtual_orbital_matching" else 1.0
    return orbital_energy_scale


def initialize_new_embeddings(
    source_embeddings, source_tokens, new_tokens, energies, occupied_orbitals,
    source_orbitals, *, initialization="new_virtual_orbital_matching", seed=0,
    orbital_energy_scale=None, random_std=0.02,
):
    if initialization not in ("new_virtual_orbital_matching", "ranked_excitation_similarity", "random"):
        raise ValueError(f"Unknown transfer initialization: {initialization}")
    orbital_energy_scale = resolve_orbital_energy_scale(initialization, orbital_energy_scale)
    if not isfinite(orbital_energy_scale) or orbital_energy_scale <= 0:
        raise ValueError("orbital_energy_scale must be positive and finite")
    if not new_tokens:
        return source_embeddings.new_empty((0, source_embeddings.shape[1])), 0
    candidates = [
        (token_id, Excitation.from_token(token, occupied_orbitals))
        for token_id, token in enumerate(source_tokens) if token["excitation"] is not None
    ] if initialization != "random" else []
    if initialization == "new_virtual_orbital_matching":
        return _initialize_t2(
            source_embeddings, source_tokens, new_tokens, candidates, energies,
            occupied_orbitals, source_orbitals, orbital_energy_scale,
        )
    generator = torch.Generator(device=source_embeddings.device).manual_seed(seed)
    rows = source_embeddings.new_empty((len(new_tokens), source_embeddings.shape[1]))
    rows.normal_(std=random_std, generator=generator)
    if initialization == "random":
        return rows, 0

    fallback_count = 0
    for row, token in enumerate(new_tokens):
        target = Excitation.from_token(token, occupied_orbitals)
        scores = ranked_excitation_scores(target, candidates, energies, orbital_energy_scale)
        if scores:
            ids, logits = zip(*scores)
            weights = torch.as_tensor(logits, device=rows.device, dtype=torch.float64).softmax(dim=0)
            rows[row] = (weights[:, None] * source_embeddings[list(ids)]).sum(dim=0).to(rows.dtype)
        elif candidates:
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
    # Rows are identified by their Pauli word and parameter; the target may
    # choose a different excitation representative and physical angle.
    if [token_key(token) for token in source_tokens] != [
        token_key(token) for token in target_tokens[:source_size]
    ]:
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
    expanded_embeddings = torch.cat((
        source_embeddings.to(target_state[input_embedding].dtype),
        new_rows.to(target_state[input_embedding].dtype),
    ))
    source_state[input_embedding] = source_state[output_embedding] = expanded_embeddings
    model.load_state_dict(source_state, strict=True)
    return fallback_count
