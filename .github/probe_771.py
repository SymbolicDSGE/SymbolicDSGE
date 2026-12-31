# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Throwaway probe for #771. Results go to stderr, numba dumps to stdout."""

import cmath
import ctypes
import platform
import sys

import llvmlite
import llvmlite.binding as llvm
import numba
import numpy as np
from numba import njit

from SymbolicDSGE._symbolic_printers.residual_printer import (
    C128Ops,
    ResidualLayout,
    ResidualPrinter,
)
from SymbolicDSGE.core import compile_model, parse_config
from SymbolicDSGE.core.resolvers import resolve_ss_seed

MODEL = "tests/fixtures/models/rbc_multishock_second_order.yaml"


def log(*args):
    print("PROBE", *args, file=sys.stderr, flush=True)


@njit
def euler_steps(cur, fwd, par):
    lc = cmath.log(cur[5])
    m = (-par[1]) * lc
    e = cmath.exp(m)
    lf = cmath.log(fwd[5])
    ef = cmath.exp((-par[1]) * lf)
    pe = par[0] * ef
    lk = cmath.log(cur[0])
    mk = ((-complex(1.0, 0.0)) + par[2]) * lk
    ek = cmath.exp(mk)
    inner = (complex(1.0, 0.0) - par[3]) + ((par[2] * ek) * cmath.exp(fwd[1]))
    rhs = (pe * inner) * cmath.exp(cur[2])
    return np.array([lc, m, e, lf, ef, pe, lk, mk, ek, inner, rhs, e - rhs])


STEPS = (
    "log c",
    "-g*log c",
    "exp",
    "log c'",
    "exp'",
    "b*exp'",
    "log k",
    "(a-1)*log k",
    "exp k",
    "inner",
    "rhs",
    "out[0]",
)


def main():
    log("python", sys.version.split()[0], platform.machine(), platform.libc_ver())
    log("numba", numba.__version__, "llvmlite", llvmlite.__version__)
    log("host cpu", llvm.get_host_cpu_name())

    config = parse_config(MODEL)
    compiled = compile_model(config)
    conf = config.with_parameters({})
    conf.lock()
    params = conf.calibration.parameters
    seed = resolve_ss_seed(
        conf, compiled.layout, ss_seed={"c": 0.0, "k": 0.0}, params=params
    )
    par = np.fromiter(params.values(), dtype=np.float64, count=compiled.n_par)

    layout = ResidualLayout.from_compiled(compiled)
    for line in ResidualPrinter(C128Ops()).emit(compiled.objective_eqs, layout):
        log("src", line.strip())

    x = seed.astype(np.complex128)
    par_c = par.astype(np.complex128)
    eps = np.zeros(compiled.n_exog, dtype=np.complex128)
    out = np.full(compiled.n_var, complex(-1.0, -1.0), dtype=np.complex128)
    log("vars", compiled.var_names, "seed", x)

    print("=== residual cfunc ===", flush=True)
    cf = compiled.construct_objective_cfunc()
    proto = ctypes.CFUNCTYPE(None, *([ctypes.c_void_p] * 6))
    fn = proto(cf.address)
    fn(
        x.ctypes.data,
        x.ctypes.data,
        x.ctypes.data,
        eps.ctypes.data,
        par_c.ctypes.data,
        out.ctypes.data,
    )
    for i, v in enumerate(out):
        log("out", i, float(v.real), float(v.imag))

    print("=== euler steps ===", flush=True)
    for name, v in zip(STEPS, euler_steps(x, x, par_c)):
        log("step", f"{name:>12}", float(v.real), float(v.imag))


if __name__ == "__main__":
    main()
