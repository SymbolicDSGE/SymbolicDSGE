# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Locate the native build toolchain for SymbolicDSGE.

``setup.py`` imports the resolvers and calls them while building. Each returns
what it located or raises ``ToolchainError`` with an install hint.
``python -m toolchain`` runs every check, including ones a build leaves to the
compiler, and reports them all.

Standard library only: the report must run before any build dependency is
installed.
"""

from __future__ import annotations

import enum
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from collections.abc import Callable
from typing import Literal

Family = Literal["clang", "gcc"]

_MACOS_LLVM_HINT = "\n".join(
    [
        "brew install llvm libomp",
        'export CC="$(brew --prefix llvm)/bin/clang"',
        'export CFLAGS="-I$(brew --prefix libomp)/include"',
        'export LDFLAGS="-L$(brew --prefix libomp)/lib'
        ' -Wl,-rpath,$(brew --prefix libomp)/lib"',
    ]
)
_LINUX_COMPILER_HINT = (
    "Install GCC from your distribution (e.g. sudo apt install gcc),"
    " or set CC to an installed GCC or clang."
)
_WINDOWS_LLVM_HINT = "\n".join(
    [
        "winget install -e --id LLVM.LLVM",
        r"Then add LLVM's bin directory (C:\Program Files\LLVM\bin) to PATH.",
    ]
)
# The SDK component is versioned; bump it when the installer's catalog drops it.
_WINDOWS_BUILD_TOOLS_HINT = "\n".join(
    [
        "winget install -e --id Microsoft.VisualStudio.BuildTools --override"
        ' "--passive --wait --norestart'
        " --add Microsoft.VisualStudio.Component.VC.Tools.{toolset}"
        ' --add Microsoft.VisualStudio.Component.Windows11SDK.26100"',
        "Without winget: install Build Tools for Visual Studio from"
        " https://visualstudio.microsoft.com/visual-cpp-build-tools/"
        ' and select "Desktop development with C++".',
    ]
)

_OPENMP_PROBE = """\
#include <omp.h>
int main(void) {
  int n = 0;
#pragma omp parallel reduction(+ : n)
  n += 1;
  return n > 0 && omp_get_max_threads() > 0 ? 0 : 1;
}
"""


class ToolchainError(RuntimeError):
    """A missing or unusable toolchain component, with an install hint."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(f"{message}\n{hint}" if hint else message)
        self.message = message
        self.hint = hint


def unix_compiler(cc: str) -> tuple[str, Family]:
    """``(path, family)`` of ``cc``, the family is read from its ``--version`` banner."""
    hint = _MACOS_LLVM_HINT if sys.platform == "darwin" else _LINUX_COMPILER_HINT
    path = shutil.which(cc)
    if path is None:
        raise ToolchainError(f"C compiler {cc!r} not found on PATH.", hint)
    try:
        banner = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=60, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolchainError(f"{path} --version failed: {exc}", hint) from exc

    if "Apple clang" in banner:
        raise ToolchainError(
            f"{path} is Apple clang, which does not accept -fopenmp.", _MACOS_LLVM_HINT
        )
    if "clang" in banner:
        return path, "clang"
    if "Free Software Foundation" in banner:
        return path, "gcc"
    raise ToolchainError(f"{path} is neither GCC nor clang.", hint)


def lto_archiver(path: str, family: Family) -> str:
    """The archiver reading ``path``'s LTO objects, from the compiler's install."""
    if family == "clang":
        archiver = os.path.join(os.path.dirname(os.path.realpath(path)), "llvm-ar")
        if os.path.isfile(archiver):
            return archiver
        hint = (
            _MACOS_LLVM_HINT
            if sys.platform == "darwin"
            else "Install the LLVM tools for this clang (e.g. sudo apt install llvm)."
        )
        raise ToolchainError(f"llvm-ar not found beside {path}.", hint)

    base = os.path.basename(path)
    candidates = [shutil.which("gcc-ar")]
    if "gcc" in base:
        sibling = base.replace("gcc", "gcc-ar")
        candidates.insert(0, os.path.join(os.path.dirname(path), sibling))
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    raise ToolchainError(
        f"gcc-ar not found for {path}.",
        "gcc-ar ships with GCC; reinstall your distribution's gcc package.",
    )


def lto_linker(clang: str) -> str:
    """``ld.lld`` beside ``clang``: GNU ld reads bitcode only through LLVMgold."""
    linker = os.path.join(os.path.dirname(os.path.realpath(clang)), "ld.lld")
    if os.path.isfile(linker):
        return linker
    raise ToolchainError(
        f"ld.lld not found beside {clang}.",
        "Install lld for this clang (e.g. sudo apt install lld).",
    )


def lto_toolchain(cc: str) -> tuple[list[str], str]:
    """LTO flags and the LTO-aware archiver for the unix compiler ``cc``."""
    path, family = unix_compiler(cc)
    archiver = lto_archiver(path, family)
    if family == "gcc":
        flags = ["-flto=auto"]
    elif sys.platform == "darwin":
        flags = ["-flto=thin"]
    else:
        lto_linker(path)
        flags = ["-flto=thin", "-fuse-ld=lld"]
    return [*flags, "-fvisibility=hidden"], archiver


def clang_cl_tools() -> tuple[str, str, str]:
    """``clang-cl`` with the accompanying ``lld-link`` and ``llvm-lib``."""
    found = shutil.which("clang-cl.exe")
    if found is None:
        raise ToolchainError("clang-cl.exe not found on PATH.", _WINDOWS_LLVM_HINT)
    clang_cl = os.path.realpath(found)
    bindir = os.path.dirname(clang_cl)
    lld_link = os.path.join(bindir, "lld-link.exe")
    llvm_lib = os.path.join(bindir, "llvm-lib.exe")
    missing = [
        os.path.basename(p) for p in (lld_link, llvm_lib) if not os.path.isfile(p)
    ]
    if missing:
        raise ToolchainError(
            ", ".join(missing) + f" not found beside {clang_cl}.", _WINDOWS_LLVM_HINT
        )
    return clang_cl, lld_link, llvm_lib


def openmp_runtime(clang_cl: str) -> tuple[str, str]:
    """``(lib_dir, dll)`` of the libomp shipped with ``clang_cl``'s LLVM install."""
    bindir = os.path.dirname(clang_cl)
    lib_dir = os.path.join(os.path.dirname(bindir), "lib")
    dll = os.path.join(bindir, "libomp.dll")
    absent = [
        p for p in (os.path.join(lib_dir, "libomp.lib"), dll) if not os.path.isfile(p)
    ]
    if absent:
        raise ToolchainError(
            "Not found: " + ", ".join(absent) + ".",
            "libomp ships with the LLVM release:\n" + _WINDOWS_LLVM_HINT,
        )
    return lib_dir, dll


def _default_cc() -> str:
    cc = os.environ["CC"] if "CC" in os.environ else sysconfig.get_config_var("CC")
    parts = shlex.split(cc) if cc else []
    if not parts:
        hint = _MACOS_LLVM_HINT if sys.platform == "darwin" else _LINUX_COMPILER_HINT
        raise ToolchainError(
            "CC is unset and Python's build configuration names no compiler.", hint
        )
    return parts[0]


def _openmp_probe(path: str, family: Family) -> None:
    cppflags, cflags, ldflags = (
        shlex.split(os.environ.get(var, ""))
        for var in ("CPPFLAGS", "CFLAGS", "LDFLAGS")
    )
    with tempfile.TemporaryDirectory() as tmp:
        source = os.path.join(tmp, "probe.c")
        with open(source, "w") as f:
            f.write(_OPENMP_PROBE)
        command = [
            path, *cppflags, *cflags, "-fopenmp", source,
            "-o", os.path.join(tmp, "probe"), *ldflags,
        ]  # fmt: skip
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120
            )
            output = (result.stderr or result.stdout).strip()
            ok = result.returncode == 0
        except (OSError, subprocess.SubprocessError) as exc:
            output, ok = str(exc), False
    if ok:
        return

    if sys.platform == "darwin":
        hint = _MACOS_LLVM_HINT
    elif family == "clang":
        hint = "Install the OpenMP runtime for this clang (e.g. sudo apt install libomp-dev)."
    else:
        hint = (
            "libgomp ships with GCC; install your distribution's libgomp"
            " package if it is packaged separately."
        )
    tail = "\n".join(output.splitlines()[-5:])
    raise ToolchainError(
        f"{path} -fopenmp could not build an OpenMP program:\n{tail}", hint
    )


def _msvc_python() -> None:
    if sysconfig.get_platform().startswith("mingw"):
        raise ToolchainError(
            "This Python is built with MinGW; the build needs an MSVC-built CPython.",
            "Use a CPython from python.org, the Microsoft Store, or uv python install.",
        )


def _build_tools() -> None:
    arm64 = sysconfig.get_platform() == "win-arm64"
    components = (
        f"Microsoft.VisualStudio.Component.VC.Tools.{'arm64' if arm64 else 'x86.x64'}",
        "Microsoft.VisualStudio.Workload.WDExpress",
    )
    root = os.environ.get("ProgramFiles(x86)") or os.environ.get("ProgramFiles")
    if root:
        vswhere = os.path.join(
            root, "Microsoft Visual Studio", "Installer", "vswhere.exe"
        )
        for component in components:
            command = [
                vswhere, "-latest", "-prerelease", "-requires", component,
                "-property", "installationPath", "-products", "*",
            ]  # fmt: skip
            try:
                result = subprocess.run(command, capture_output=True, check=True)
                install = result.stdout.decode("mbcs").strip()
            except (OSError, subprocess.CalledProcessError, UnicodeDecodeError):
                continue
            if install and os.path.isdir(
                os.path.join(install, "VC", "Auxiliary", "Build")
            ):
                return
    raise ToolchainError(
        f"No Visual Studio installation with {components[0]} found.",
        _WINDOWS_BUILD_TOOLS_HINT.format(toolset="ARM64" if arm64 else "x86.x64"),
    )


class _Status(enum.Enum):
    PASSED = "Passed"
    FAILED = "Failed"
    SKIPPED = "Skipped"


_COLORS: dict[_Status, str] = {
    _Status.PASSED: "32",
    _Status.FAILED: "31",
    _Status.SKIPPED: "33",
}


class _Report:
    def __init__(self) -> None:
        self.ok = True
        self.color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        # Workaround enabling ANSI escapes in legacy windows console (cmd.exe).
        if self.color and os.name == "nt":
            os.system("")

    def line(self, name: str, status: _Status) -> None:
        colored = (
            f"\033[{_COLORS[status]}m{status.value}\033[0m"
            if self.color
            else status.value
        )
        print(name.ljust(79 - len(status.value), ".") + colored, flush=True)

    def fail(self, name: str, error: ToolchainError) -> None:
        self.ok = False
        self.line(name, _Status.FAILED)
        for text in error.message.splitlines():
            print("- " + text)
        if error.hint:
            print("- hint:")
            for text in error.hint.splitlines():
                print("    " + text)

    def check(self, name: str, check: Callable[[], object]) -> None:
        try:
            check()
        except ToolchainError as exc:
            self.fail(name, exc)
        else:
            self.line(name, _Status.PASSED)


def _unix_report(report: _Report) -> None:
    try:
        path, family = unix_compiler(_default_cc())
    except ToolchainError as exc:
        report.fail("C compiler", exc)
        report.line("LTO archiver", _Status.SKIPPED)
        report.line("OpenMP", _Status.SKIPPED)
        return
    report.line("C compiler", _Status.PASSED)
    report.check("LTO archiver", lambda: lto_archiver(path, family))
    if family == "clang" and sys.platform != "darwin":
        report.check("LTO linker", lambda: lto_linker(path))
    report.check("OpenMP", lambda: _openmp_probe(path, family))


def _windows_report(report: _Report) -> None:
    report.check("Python interpreter", _msvc_python)
    try:
        clang_cl, _, _ = clang_cl_tools()
    except ToolchainError as exc:
        report.fail("LLVM tools", exc)
        report.line("OpenMP runtime", _Status.SKIPPED)
    else:
        report.line("LLVM tools", _Status.PASSED)
        report.check("OpenMP runtime", lambda: openmp_runtime(clang_cl))
    report.check("MSVC Build Tools", _build_tools)


def _main() -> int:
    report = _Report()
    if os.name == "nt":
        _windows_report(report)
    else:
        _unix_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(_main())
