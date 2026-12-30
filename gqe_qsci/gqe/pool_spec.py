import numpy as np


POOL_SPEC_VERSION = 1


def token_key(token):
    return token["pauli"], token["parameter"]


def describe_orbitals(molecule):
    return {
        "atoms": list(molecule.mol.elements),
        "coordinates_bohr": molecule.mol.atom_coords().tolist(),
        "basis": molecule.basis,
        "charge": molecule.mol.charge,
        "spin": molecule.spin,
        "electrons": list(molecule.nelec),
        "indices": list(molecule.active_indices),
        "coefficients": molecule.hf.mo_coeff[:, molecule.active_indices].tolist(),
    }


def build_pool_spec(molecule, settings, tokens):
    return {
        "version": POOL_SPEC_VERSION,
        "orbitals": describe_orbitals(molecule),
        "settings": settings,
        "tokens": tokens,
    }


def validate_pool_spec(spec, molecule, settings, *, expanding):
    if spec.get("version") != POOL_SPEC_VERSION:
        raise ValueError("Unsupported operator pool specification version")
    if spec["settings"] != settings:
        raise ValueError("Operator pool settings differ from the checkpoint")
    source = spec["orbitals"]
    target = describe_orbitals(molecule)
    if expanding and target["spin"] != 0:
        raise ValueError("Active-space transfer requires a closed-shell RHF reference")
    for field in ("atoms", "basis", "charge", "spin", "electrons"):
        if source[field] != target[field]:
            raise ValueError(f"Checkpoint and target differ in {field}")
    if not np.allclose(source["coordinates_bohr"], target["coordinates_bohr"], rtol=0, atol=1e-10):
        raise ValueError("Checkpoint and target molecular geometries differ")
    source_count = len(source["indices"])
    target_count = len(target["indices"])
    if (expanding and source_count >= target_count) or (not expanding and source_count != target_count):
        raise ValueError("Transfer requires a larger active space; resume requires the same active space")
    if source["indices"] != target["indices"][:source_count]:
        raise ValueError("Source active orbitals must be a prefix of the target active orbitals")
    target_coefficients = np.asarray(target["coefficients"])[:, :source_count]
    source_coefficients = np.asarray(source["coefficients"])
    if source_coefficients.shape != target_coefficients.shape or not np.allclose(
        source_coefficients, target_coefficients, rtol=0, atol=1e-7
    ):
        raise ValueError("Shared canonical orbitals differ in order, phase, or coefficients")


def validate_resume_tokens(saved, current):
    def identities(tokens):
        return [(token["excitation"], token["pauli"], token["parameter"]) for token in tokens]

    if identities(saved) != identities(current) or not np.allclose(
        [token["angle"] for token in saved], [token["angle"] for token in current], rtol=0, atol=1e-10
    ):
        raise ValueError("The rebuilt operator vocabulary differs from the resume checkpoint")
