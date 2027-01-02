---
tags:
    - info
hide:
    - footer
---

# Introduction

SymbolicDSGE is a DSGE engine with a symbolic model specification infrastructure and a compiled numerical backend. The library supports elementary model exploration routines like moments and IRFs, provides an estimation framework, and maintains a declarative Monte Carlo experiment pipeline that allows chained operations executed natively in parallel. SymbolicDSGE supports a variety of research workflows and aspires to enable extensive finite-sample experimentation on consumer-grade hardware with its in-house Monte Carlo engine. Additionally, SymbolicDSGE maintains experiment bundling and sharing capabilities to facilitate scientific communications and reproducibility. Some of the key features of SymbolicDSGE include:

- YAML-based model configuration.
- Parser with a `SymPy` backend.
- Parsed models allowing for updates to equations and parameters.
- First and second order models with full support.
- Solution and simulation for OBC models.
- Theoretical moments and variance decompositions.
- IRF path/plot generation.
- Simulation.
- Shock generation with built-in distributions and support for any custom distribution via tabulation.
- Estimation workflows (`MLE`, `MAP`, adaptive MH `MCMC`).
- Data retrieval from FRED and ALFRED.
- Standalone filtering/smoothing API for multiple filter variants.
- Monte Carlo pipeline framework expressing multi-step experiments with complete native and parallel execution.

## Installation

SymbolicDSGE can be installed via PyPI using the following command for use in an environment with Python 3.11 or later:

```bash
pip install SymbolicDSGE
pip install "SymbolicDSGE[fred]" # FRED API utilities
```

If you intend to contribute to or modify the library, it is recommended to read the [contributing guidelines](./contributing.md) to set up your fork/clone smoothly.
