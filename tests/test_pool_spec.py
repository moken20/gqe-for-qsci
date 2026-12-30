from copy import deepcopy
from types import SimpleNamespace
import unittest

import numpy as np

from gqe_qsci.gqe.pool_spec import build_pool_spec, validate_pool_spec, validate_resume_tokens


def molecule(indices, coefficients=None):
    return SimpleNamespace(
        mol=SimpleNamespace(elements=["H", "H"], atom_coords=lambda: np.zeros((2, 3)), charge=0),
        basis="6-31g", spin=0, nelec=(1, 1), active_indices=indices,
        hf=SimpleNamespace(mo_coeff=np.eye(3) if coefficients is None else coefficients),
    )


class PoolSpecificationTest(unittest.TestCase):
    def test_expansion_and_resume_have_different_active_space_requirements(self):
        source = build_pool_spec(molecule([0, 1]), {}, [])
        validate_pool_spec(source, molecule([0, 1, 2]), {}, expanding=True)
        validate_pool_spec(source, molecule([0, 1]), {}, expanding=False)
        with self.assertRaisesRegex(ValueError, "same active space"):
            validate_pool_spec(source, molecule([0, 1, 2]), {}, expanding=False)

    def test_rejects_reordered_or_rephased_shared_orbitals(self):
        source = build_pool_spec(molecule([0, 1]), {}, [])
        with self.assertRaisesRegex(ValueError, "prefix"):
            validate_pool_spec(source, molecule([1, 0, 2]), {}, expanding=True)
        rephased = np.diag([1, -1, 1])
        with self.assertRaisesRegex(ValueError, "phase"):
            validate_pool_spec(source, molecule([0, 1, 2], rephased), {}, expanding=True)

    def test_resume_rejects_changed_angle_or_order(self):
        tokens = [
            {"excitation": None, "pauli": "", "parameter": None, "angle": 1.0},
            {"excitation": [0, 2], "pauli": "XIY", "parameter": None, "angle": 0.1},
        ]
        validate_resume_tokens(tokens, deepcopy(tokens))
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            validate_resume_tokens(tokens, list(reversed(tokens)))
        changed = deepcopy(tokens)
        changed[1]["angle"] += 0.1
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            validate_resume_tokens(tokens, changed)
