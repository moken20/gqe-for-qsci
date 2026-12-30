from importlib.util import find_spec, module_from_spec
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from gqe_qsci.qsci.statevector import as_scivector


class ProjectedHamiltonianTest(unittest.TestCase):
    def test_triangular_storage_and_core_shift(self):
        electronic = np.array([[1.0, -0.8], [-0.8, 2.0]])
        triangle = csr_matrix(np.tril(electronic))
        operator = SimpleNamespace(
            data=lambda: triangle.data,
            indices=lambda: triangle.indices,
            indptr=lambda: triangle.indptr,
            shape=triangle.shape,
            ecore=0.25,
        )
        pyci = SimpleNamespace(
            hamiltonian=lambda *args: SimpleNamespace(nbasis=2),
            fullci_wfn=lambda *args: SimpleNamespace(add_det=lambda det: None),
            sparse_op=lambda *args: operator,
        )
        spec = find_spec("gqe_qsci.qsci.refine.gevp")
        gevp = module_from_spec(spec)
        with patch.dict("sys.modules", {"pyci": pyci}):
            spec.loader.exec_module(gevp)
            integrals = SimpleNamespace(h1=np.zeros((2, 2)), h2=np.zeros((2,) * 4), e_core=0.25)
            solver = gevp.GEVPSolver(integrals, (1, 0), 2)
            determinants = np.array([[1, 0], [2, 0]], dtype=np.uint64)
            columns = np.array([[1, 0.3j], [0.2, 1]])
            states = [as_scivector(column, determinants) for column in columns.T]
            full = electronic + 0.25 * np.eye(2)
            projected = solver._build_projected_hamiltonian(
                determinants, columns, columns.conj().T @ columns
            )
            np.testing.assert_allclose(projected, columns.conj().T @ full @ columns)
            energies, _, selected, amplitudes = solver.solve(states, return_merged_amplitudes=True)
            expected_energies, expected_vectors = np.linalg.eigh(full)
            np.testing.assert_allclose(energies, expected_energies[:1])
            np.testing.assert_allclose(abs(amplitudes) ** 2, abs(expected_vectors[:, 0]) ** 2)
            np.testing.assert_array_equal(selected[np.argmax(abs(amplitudes))], determinants[0])

            refine_spec = find_spec("gqe_qsci.qsci.refine.pipeline")
            refine = module_from_spec(refine_spec)
            with patch.dict("sys.modules", {"gqe_qsci.qsci.refine.gevp": gevp}):
                refine_spec.loader.exec_module(refine)
            refiner = refine.RefinePipeline(integrals, (1, 0), 2)
            local = refiner.process(states, max_dim=1)
            previous = as_scivector(np.array([1.0]), determinants[1:])
            current = as_scivector(np.array([1.0]), local.determinants)
            combined = refiner.process([previous, current], max_dim=1)
            np.testing.assert_array_equal(local.determinants, determinants[:1])
            np.testing.assert_array_equal(combined.determinants, determinants[:1])
