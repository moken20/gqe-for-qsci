from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from gqe_qsci.gqe.operator_pool import PauliEvolutionPool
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

    def test_expansion_prefers_target_representative_and_keeps_source_order(self):
        identity = {"excitation": None, "pauli": "", "parameter": None, "angle": 1.0}
        source = [
            identity,
            {"excitation": [1, 3], "pauli": "Y", "parameter": None, "angle": 0.1},
            {"excitation": [0, 2], "pauli": "X", "parameter": None, "angle": 0.1},
        ]
        target_x = {"excitation": [2, 4], "pauli": "X", "parameter": None, "angle": -0.2}
        new = {"excitation": [1, 5], "pauli": "IX", "parameter": None, "angle": 0.3}
        result = PauliEvolutionPool._preserve_source_tokens(
            [identity, target_x, new], source, {(1, 3): -0.01, (0, 2): 0.4},
        )
        self.assertEqual(result, [identity, {**source[1], "angle": -0.01}, target_x, new])

    def test_expansion_appends_screened_source_excitations_in_order(self):
        pool = object.__new__(PauliEvolutionPool)
        pool.molecule = SimpleNamespace(geometry=[("H", (0, 0, 0))], basis="sto-6g", active_indices=[0, 1, 2])
        target_energies = {(2, 4): -0.3}
        all_energies = {(2, 4): -0.3, (0, 2): 1e-8}
        with patch.object(pool, "generate_excitations", side_effect=[target_energies, all_energies]), \
                patch("gqe_qsci.gqe.operator_pool.tq.Molecule") as molecule_class:
            circuits = list(pool.iter_excitation_circuits(1e-6, ((0, 2), (1, 3), (2, 4))))
        self.assertEqual([excitation for excitation, _ in circuits], [(2, 4), (0, 2), (1, 3)])
        self.assertEqual(
            [call.kwargs["angle"] for call in molecule_class.return_value.make_excitation_gate.call_args_list],
            [-0.3, 1e-8, 0.0],
        )

    def test_resume_rebuilds_saved_angles_without_expanding(self):
        saved = [
            {"excitation": None, "pauli": "", "parameter": None, "angle": 1.0},
            {"excitation": [0, 2], "pauli": "XIY", "parameter": None, "angle": 0.12},
        ]
        mock_molecule = SimpleNamespace(norb=3, nelec=(1, 1))
        with patch.object(PauliEvolutionPool, "iter_excitation_circuits") as generate:
            pool = PauliEvolutionPool(mock_molecule, params=None, resume_tokens=saved)
        generate.assert_not_called()
        self.assertEqual(pool.tokens, saved)
        self.assertAlmostEqual(complex(next(iter(pool[1])).get_coefficient()).real, 0.12)
