import cudaq
import pyci
import numpy as np
import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access an NVIDIA GPU")
    print(f"PyTorch CUDA {torch.version.cuda}: {torch.cuda.get_device_name(0)}")
    torch.testing.assert_close(torch.ones(1, device="cuda").cpu(), torch.ones(1))

    cudaq.set_target("nvidia")
    kernel = cudaq.make_kernel()
    kernel.x(kernel.qalloc())
    counts = dict(cudaq.sample(kernel, shots_count=16).items())
    if counts != {"1": 16}:
        raise RuntimeError(f"Unexpected CUDA-Q sample counts: {counts}")
    print("CUDA-Q NVIDIA sampling: OK")

    hamiltonian = pyci.hamiltonian(0.25, np.diag([1.0, 2.0]), np.zeros((2,) * 4))
    wavefunction = pyci.fullci_wfn(2, 1, 0)
    wavefunction.add_det(np.array([1, 0], dtype=np.uint64))
    energies, _ = pyci.sparse_op(hamiltonian, wavefunction).solve()
    np.testing.assert_allclose(energies, [1.25])
    print("PyCI CPU diagonalization: OK")


if __name__ == "__main__":
    main()
