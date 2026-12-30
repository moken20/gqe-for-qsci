from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pyscf import scf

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
