from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from pyscf import fci, scf

from gqe_qsci.molecule import PySCFMolecule


class MeanFieldTest(unittest.TestCase):
    def test_stretched_n2_reconverges_and_uses_a_different_cache(self):
        geometry = SimpleNamespace(type="linear_chain", atoms=["N", "N"], bond_length=2.5)
        settings = dict(geometry=geometry, basis="6-31g", nelecas=10, norbcas=10, spin=0, charge=0)

        with TemporaryDirectory() as temp_dir, patch("gqe_qsci.molecule.Path", return_value=Path(temp_dir)):
            with patch.object(PySCFMolecule, "_run_mean_field", lambda molecule: scf.RHF(molecule.mol).run()):
                unchecked = PySCFMolecule(**settings)
            stabilized = PySCFMolecule(**settings)

        self.assertFalse(unchecked.hf.stability(return_status=True)[2])
        self.assertTrue(stabilized.hf.converged)
        self.assertTrue(stabilized.hf.stability(return_status=True)[2])
        self.assertLess(stabilized.hf.e_tot, unchecked.hf.e_tot - 0.1)
        self.assertNotEqual(stabilized._cache_key, unchecked._cache_key)


class CasciTest(unittest.TestCase):
    def _h2(self):
        geometry = SimpleNamespace(type="linear_chain", atoms=["H", "H"], bond_length=0.74)
        return dict(geometry=geometry, basis="sto-3g", nelecas=2, norbcas=2, spin=0, charge=0)

    def test_compute_casci_uses_tight_solver_and_ignores_legacy_cache(self):
        settings = self._h2()
        with TemporaryDirectory() as temp_dir, patch("gqe_qsci.molecule.Path", return_value=Path(temp_dir)):
            molecule = PySCFMolecule(**settings)
            legacy = molecule._cache_dir / f"{molecule._cache_key}_casci.npz"
            np.savez(legacy, energy=0.0)

            captured = {}
            original_kernel = fci.direct_spin1.FCI.kernel

            def wrapped(solver, *args, **kwargs):
                captured["kwargs"] = kwargs
                captured["conv_tol"] = solver.conv_tol
                return original_kernel(solver, *args, **kwargs)

            with patch.object(fci.direct_spin1.FCI, "kernel", wrapped):
                energy = molecule.compute_casci()

            self.assertEqual(captured["kwargs"]["tol"], 1e-12)
            self.assertEqual(captured["kwargs"]["max_space"], 500)
            self.assertEqual(captured["kwargs"]["max_cycle"], 10000)
            self.assertIsInstance(energy, float)
            self.assertLess(energy, molecule.hf.e_tot)
            self.assertNotEqual(energy, 0.0)

            with patch.object(fci.direct_spin1.FCI, "kernel", side_effect=AssertionError("cache miss")):
                cached = molecule.compute_casci()
            self.assertEqual(cached, energy)
