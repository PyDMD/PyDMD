from builtins import range

import numpy as np
import pytest
from pytest import raises

from pydmd import CDMD, DMD, RDMD
from pydmd.fbdmd import FbDMD


def create_noisy_data():
    mu = 0.0
    sigma = 0.0  # noise standard deviation
    m = 100  # number of snapshot
    noise = np.random.normal(mu, sigma, m)  # gaussian noise
    A = np.array([[1.0, 1.0], [-1.0, 2.0]])
    A /= np.sqrt(3)
    n = 2
    X = np.zeros((n, m))
    X[:, 0] = np.array([0.5, 1.0])
    # evolve the system and perturb the data with noise
    for k in range(1, m):
        X[:, k] = A.dot(X[:, k - 1])
        X[:, k - 1] += noise[k - 1]
    return X


sample_data = create_noisy_data()


def test_modes_shape():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    assert dmd.modes.shape[1] == 2


def test_truncation_shape():
    dmd = FbDMD(svd_rank=1)
    dmd.fit(X=sample_data)
    assert dmd.modes.shape[1] == 1


def test_dynamics():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    assert dmd.dynamics.shape == (2, 100)


def test_eigs_1():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    assert len(dmd.eigs) == 2


def test_eigs_2():
    dmd = FbDMD(svd_rank=1)
    dmd.fit(X=sample_data)
    assert len(dmd.eigs) == 1


def test_eigs_modulus_1():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    np.testing.assert_almost_equal(np.linalg.norm(dmd.eigs[0]), 1.0, decimal=6)


def test_eigs_modulus_2():
    dmd = FbDMD(svd_rank=-1, exact=True)
    dmd.fit(X=sample_data)
    np.testing.assert_almost_equal(np.linalg.norm(dmd.eigs[1]), 1.0, decimal=6)


def test_reconstructed_data():
    # sample_data is a noise-free trajectory x_{k+1} = A x_k of a linear
    # system, so the reconstruction must reproduce it.
    dmd = FbDMD(exact=True, svd_rank=-1)
    dmd.fit(X=sample_data)
    assert np.allclose(dmd.reconstructed_data, sample_data)


def test_sorted_eigs_default():
    dmd = FbDMD(svd_rank=-1)
    assert dmd.operator._sorted_eigs == False


def test_sorted_eigs_param():
    dmd = FbDMD(svd_rank=-1, sorted_eigs="real")
    assert dmd.operator._sorted_eigs == "real"


def test_get_bitmask_default():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    assert np.all(dmd.modes_activation_bitmask == True)


def test_set_bitmask():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)

    new_bitmask = np.full(len(dmd.amplitudes), True, dtype=bool)
    new_bitmask[[0]] = False
    dmd.modes_activation_bitmask = new_bitmask

    assert dmd.modes_activation_bitmask[0] == False
    assert np.all(dmd.modes_activation_bitmask[1:] == True)


def test_not_fitted_get_bitmask_raises():
    dmd = FbDMD(svd_rank=-1)
    with raises(RuntimeError):
        print(dmd.modes_activation_bitmask)


def test_not_fitted_set_bitmask_raises():
    dmd = FbDMD(svd_rank=-1)
    with raises(RuntimeError):
        dmd.modes_activation_bitmask = np.full(3, True, dtype=bool)


def test_raise_wrong_dtype_bitmask():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)
    with raises(RuntimeError):
        dmd.modes_activation_bitmask = np.full(3, 0.1)


def test_fitted():
    dmd = FbDMD(svd_rank=-1)
    assert not dmd.fitted
    dmd.fit(X=sample_data)
    assert dmd.fitted


def test_bitmask_amplitudes():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)

    old_n_amplitudes = dmd.amplitudes.shape[0]
    retained_amplitudes = np.delete(dmd.amplitudes, [0, -1])

    new_bitmask = np.full(dmd.amplitudes.shape[0], True, dtype=bool)
    new_bitmask[[0, -1]] = False
    dmd.modes_activation_bitmask = new_bitmask

    assert dmd.amplitudes.shape[0] == old_n_amplitudes - 2
    np.testing.assert_almost_equal(dmd.amplitudes, retained_amplitudes)


def test_bitmask_eigs():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)

    old_n_eigs = dmd.eigs.shape[0]
    retained_eigs = np.delete(dmd.eigs, [0, -1])

    new_bitmask = np.full(dmd.amplitudes.shape[0], True, dtype=bool)
    new_bitmask[[0, -1]] = False
    dmd.modes_activation_bitmask = new_bitmask

    assert dmd.eigs.shape[0] == old_n_eigs - 2
    np.testing.assert_almost_equal(dmd.eigs, retained_eigs)


def test_bitmask_modes():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)

    old_n_modes = dmd.modes.shape[1]
    retained_modes = np.delete(dmd.modes, [0, -1], axis=1)

    new_bitmask = np.full(dmd.amplitudes.shape[0], True, dtype=bool)
    new_bitmask[[0, -1]] = False
    dmd.modes_activation_bitmask = new_bitmask

    assert dmd.modes.shape[1] == old_n_modes - 2
    np.testing.assert_almost_equal(dmd.modes, retained_modes)


def test_reconstructed_data_with_bitmask():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=sample_data)

    new_bitmask = np.full(dmd.amplitudes.shape[0], True, dtype=bool)
    new_bitmask[[0, -1]] = False
    dmd.modes_activation_bitmask = new_bitmask

    dmd.reconstructed_data
    assert True


def test_getitem_modes():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=np.load("tests/test_datasets/input_sample.npy"))
    old_n_modes = dmd.modes.shape[1]

    assert dmd[[0, -1]].modes.shape[1] == 2
    np.testing.assert_almost_equal(dmd[[0, -1]].modes, dmd.modes[:, [0, -1]])

    assert dmd.modes.shape[1] == old_n_modes

    assert dmd[1::2].modes.shape[1] == old_n_modes // 2
    np.testing.assert_almost_equal(dmd[1::2].modes, dmd.modes[:, 1::2])

    assert dmd.modes.shape[1] == old_n_modes

    assert dmd[[1, 3]].modes.shape[1] == 2
    np.testing.assert_almost_equal(dmd[[1, 3]].modes, dmd.modes[:, [1, 3]])

    assert dmd.modes.shape[1] == old_n_modes

    assert dmd[2].modes.shape[1] == 1
    np.testing.assert_almost_equal(np.squeeze(dmd[2].modes), dmd.modes[:, 2])

    assert dmd.modes.shape[1] == old_n_modes


def test_getitem_raises():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=np.load("tests/test_datasets/input_sample.npy"))

    with raises(ValueError):
        dmd[[0, 1, 1, 0, 1]]
    with raises(ValueError):
        dmd[[True, True, False, True]]
    with raises(ValueError):
        dmd[1.0]


def test_correct_amplitudes():
    dmd = FbDMD(svd_rank=-1)
    dmd.fit(X=np.load("tests/test_datasets/input_sample.npy"))
    np.testing.assert_array_almost_equal(dmd.amplitudes, dmd._b)


def _synthetic_oscillator(rotate=False):
    rng = np.random.default_rng(0)
    B = rng.standard_normal((20, 6))
    B /= np.linalg.norm(B, axis=0, keepdims=True)
    if rotate:
        B = np.linalg.qr(rng.standard_normal((20, 20)))[0] @ B
    dt = 0.002
    t = np.arange(200) * dt
    freqs = (4.0, 20.0, 50.0)
    amps = (1.0, 0.8, 0.6)
    C = np.vstack(
        [
            v
            for a, f in zip(amps, freqs)
            for v in (
                a * np.cos(2 * np.pi * f * t),
                a * np.sin(2 * np.pi * f * t),
            )
        ]
    )
    true_eigs = np.array(
        [np.exp(s * 2j * np.pi * f * dt) for f in freqs for s in (1, -1)]
    )
    return B @ C, true_eigs


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize(
    "make_dmd",
    [
        pytest.param(
            lambda: DMD(svd_rank=6, forward_backward=True), id="DMD-fb"
        ),
        pytest.param(lambda: FbDMD(svd_rank=6), id="FbDMD"),
        pytest.param(
            lambda: CDMD(
                svd_rank=6,
                compression_matrix=np.eye(20),
                forward_backward=True,
            ),
            id="CDMD-fb",
        ),
        pytest.param(
            lambda: RDMD(svd_rank=6, forward_backward=True, seed=0),
            id="RDMD-fb",
        ),
    ],
)
def test_forward_backward_shared_basis_eigenvalues(make_dmd, rotate):
    """Noise-free fbDMD eigenvalues must be invariant to basis rotations."""
    data, true_eigs = _synthetic_oscillator(rotate=rotate)
    eigs = make_dmd().fit(data).eigs
    for lam in true_eigs:
        assert np.min(np.abs(eigs - lam)) < 1e-10


@pytest.mark.parametrize(
    "make_dmd",
    [
        pytest.param(
            lambda: DMD(svd_rank=6, forward_backward=False), id="DMD-fwd"
        ),
        pytest.param(
            lambda: CDMD(
                svd_rank=6,
                compression_matrix=np.eye(20),
                forward_backward=False,
            ),
            id="CDMD-fwd",
        ),
        pytest.param(
            lambda: RDMD(svd_rank=6, forward_backward=False, seed=0),
            id="RDMD-fwd",
        ),
    ],
)
def test_forward_only_eigenvalues_unchanged(make_dmd):
    """Ensure forward_backward=False recovers exact noise-free eigenvalues."""
    data, true_eigs = _synthetic_oscillator(rotate=False)
    eigs = make_dmd().fit(data).eigs
    for lam in true_eigs:
        assert np.min(np.abs(eigs - lam)) < 1e-10


def _complex_system():
    rng = np.random.default_rng(0)
    n_sensors, n_modes, n_snapshots = 15, 4, 100
    true_eigs = np.exp(
        np.array([0.01, -0.02, 0.0, -0.01])
        + 1j * np.array([0.3, 1.1, -0.7, 1.4])
    )
    B = rng.standard_normal((n_sensors, n_modes)) + 1j * rng.standard_normal(
        (n_sensors, n_modes)
    )
    b0 = rng.standard_normal(n_modes) + 1j * rng.standard_normal(n_modes)
    dynamics = b0[:, None] * true_eigs[:, None] ** np.arange(n_snapshots)
    return B @ dynamics, true_eigs


@pytest.mark.parametrize(
    "make_dmd",
    [
        pytest.param(
            lambda: DMD(svd_rank=4, forward_backward=True), id="DMD-fb"
        ),
        pytest.param(
            lambda: CDMD(
                svd_rank=4,
                compression_matrix=np.eye(15),
                forward_backward=True,
            ),
            id="CDMD-fb",
        ),
    ],
)
def test_forward_backward_complex_data_eigenvalues(make_dmd):
    """Noise-free complex data: fbDMD must recover the exact eigenvalues."""
    # X holds the first 99 snapshots. The ratio of its first to its fourth
    # singular value, s1 / s4, is 3.0. The eigenvector matrix V of the
    # rank-4 operator has condition number 1.8. With m = 100 snapshots and
    # eps the machine epsilon, the roundoff bound
    # m * cond(V) * (s1 / s4)**2 * eps is about 4e-13.
    data, true_eigs = _complex_system()
    eigs = make_dmd().fit(data).eigs
    for lam in true_eigs:
        assert np.min(np.abs(eigs - lam)) < 1e-10
