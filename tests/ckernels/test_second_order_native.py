# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Native second-order assembly (#248): sdsge_second_order vs the numpy oracle.

The C kernel is the allocation-free row-major transcription of
core.second_order.solve_second_order; here it is checked to reproduce that oracle
to machine precision on models of different (n, nx, ny) shapes. The numpy side is
itself pinned to Dynare in tests/core/test_second_order_rbc.py and
tests/core/test_second_order_multishock.py, so parity here plus those goldens
chains the native path to the independent solver.
"""

from __future__ import annotations

import numpy as np
import pytest

from SymbolicDSGE._ckernels.core._core import (
    bicomplex_hessian,
    klein_preprocess,
    second_order,
)
from SymbolicDSGE.core import compile_model
from SymbolicDSGE.core import parse_config
from SymbolicDSGE.core.solver_backend import klein_solve
from SymbolicDSGE.core.resolvers import resolve_ss_seed, shock_covariance
from _oracles.core import _solve_second_order_numpy

_BLOCKS = ("gxx", "hxx", "gxu", "hxu", "guu", "huu", "gss", "hss")


def _drive(path):
    model = parse_config(path)
    compiled = compile_model(model)
    n_eq = len(compiled.var_names)
    n_state = compiled.n_state
    calib = model.calibration.parameters
    par = np.array([float(calib[p]) for p in compiled.calib_params], dtype=np.float64)
    cf = compiled.construct_objective_cfunc()
    cf_bc = compiled.construct_objective_cfunc_bicomplex()

    # Config steady state, resolved at run time (RBC -> [0, k_ss, c_ss];
    # deviation-form models -> 0). No file I/O at collection time.
    ss = resolve_ss_seed(model, compiled.layout)

    a, b, _, _ = klein_preprocess(cf.address, ss, par, n_eq, compiled.n_exog)
    sol = klein_solve(compiled, par, ss)
    f_xx = bicomplex_hessian(cf_bc.address, ss, par, compiled.n_exog, n_eq)
    return (
        a,
        b,
        f_xx,
        np.real(sol.f),
        np.real(sol.p),
        np.real(sol.B),
        shock_covariance(model),
        n_state,
    )


@pytest.mark.parametrize(
    "model_path",
    [
        "rbc_second_order",  # n=3, nx=2, ny=1
        "test",  # n=6, nx=3, ny=3
        "post82",  # n=5, nx=3, ny=2
    ],
    indirect=True,
)
def test_native_second_order_matches_numpy(model_path):
    args = _drive(model_path)

    for name, native, ref in zip(
        _BLOCKS, second_order(*args), _solve_second_order_numpy(*args)
    ):
        np.testing.assert_allclose(native, ref, rtol=0.0, atol=1e-12, err_msg=name)


def _synthetic(n, nx, ne, seed):
    """Unstructured inputs with complex pairs in both hx and A^-1 B."""
    rng = np.random.default_rng(seed)
    hx = rng.standard_normal((nx, nx))
    hx *= 0.9 / np.abs(np.linalg.eigvals(hx)).max()
    gx = rng.standard_normal((n - nx, nx))
    a = 0.5 * rng.standard_normal((n, n)) / np.sqrt(n)
    b = rng.standard_normal((n, n)) / np.sqrt(n) + 2.0 * np.eye(n)
    nz = 3 * n + ne
    f_xx = rng.standard_normal((n, nz, nz))
    f_xx = 0.5 * (f_xx + f_xx.transpose(0, 2, 1))
    bu = rng.standard_normal((n, ne))
    return a, b, f_xx, gx, hx, bu, np.eye(ne), nx


def test_native_second_order_complex_spectra_matches_numpy():
    """No model fixture has 2x2 Schur blocks in both factors of the ghxx system,
    which is the widest group the recursion solves."""
    args = _synthetic(8, 5, 3, seed=0)
    a, b, _, gx, hx, _, _, nx = args
    amat = -b.copy()
    amat[:, :nx] += a @ np.vstack([hx, gx])
    m_eig = np.linalg.eigvals(np.linalg.solve(amat, a))
    hx_eig = np.linalg.eigvals(hx)
    assert (m_eig.imag > 0).sum() >= 1
    assert (hx_eig.imag > 0).sum() >= 2

    for name, native, ref in zip(
        _BLOCKS, second_order(*args), _solve_second_order_numpy(*args)
    ):
        np.testing.assert_allclose(native, ref, rtol=0.0, atol=1e-12, err_msg=name)
