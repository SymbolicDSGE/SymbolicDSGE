# Contributing to SymbolicDSGE

> __Everybody is welcome!__
>
> Any contribution to the project is gladly accepted. Whether it's a bug report, a feature request, a code change, or just a suggestion for the direction of the project, all input is valuable and appreciated.

On this page, we will outline the contribution process and go through what a contribution can look like in several different forms. In short, the contribution process usually follows these steps:

1. Open an issue (or find an existing one)
2. Set up your environment
3. Branch from `main`
4. Make your changes and add tests if necessary
5. Run tests locally
6. Write documentation if necessary
7. Open a pull request and link the issue

## Reporting a bug

Bug report submissions end up as issues in the [GitHub repository](https://github.com/SymbolicDSGE/SymbolicDSGE).
You can open one with the [Bug report](https://github.com/SymbolicDSGE/SymbolicDSGE/issues/new?template=bug-report-website.md) issue template.

Even if you're unsure whether you found a bug in the project, it's always better to report it so we can investigate.

Familiarity with the project code is not essential to filing an informative bug report. The most useful details are the exact method call that produced the error (reproducible when possible) and the error message it produced.

## Feature requests

Similar to bug reports, feature requests also end up as issues in the repository. You can open one with the [Feature request](https://github.com/SymbolicDSGE/SymbolicDSGE/issues/new?template=feature-request-website.md) issue template.

Feature requests are a very broad category. Anything from a simple method you think is useful to an entirely new module can be a feature request.
It's generally preferable to fill out a feature request form as soon as you have a concrete idea of the feature; we can then discuss, improve, and adapt the feature to the project's structure and direction.

Of course, you can also make a fresh branch and submit your feature as a pull request. However, we can't guarantee that the feature will be merged.
Therefore, a discussion upfront is always recommended even if you want to handle the implementation completely on your own.

## Code contributions

Code contributions are also welcome, especially compared to what you might see in larger OSS projects.
However, contributing code does mean that some conventions of the repository should be followed.

First and foremost, all code contributions should be made through pull requests.
The `main` branch is the base branch for contributions and should be used as the starting point for your branch.

!!! note "Code style"

    We do not follow a strict repository-wide style guideline, but we do use `black` to format our code and `mypy` to type check it.
    The only "requirement" that isn't automatically applied is the use of type hints.
    SymbolicDSGE makes extensive use of type hints and generally favors explicitness over highly dynamic Python patterns.

    If you're contributing to an existing module, you can follow the style of the surrounding code. Otherwise, you can follow your style as long as the code remains readable in context.

### Setting up your environment

The project uses `uv` to manage the environment and dependencies. A `uv.lock` file and `pyproject.toml` are included in the repository for easy setup. If you don't have `uv` installed, run the following commands in the terminal to install it:

```bash
pip install pipx  # `uv` suggests using `pipx` for installation, but you can also use `pip` if you prefer.
pipx install uv
```

When installing the project dependencies, you want to make sure that you install the `dev` dependency group. It bundles testing, linting, and formatting dependencies. Additionally, the `jupyter` dependency group will supply the necessary packages for executing the notebooks in the repository. To quickly set up your environment, you can use the following command in the terminal:

```bash
uv sync --all-extras --all-groups # installs all optional dependencies and groups, including the `dev` group
```

!!! tip

    Syncing can build the project. Run the toolchain check described in [Building the project](#building-the-project) before your first sync.

This command will create a virtual environment, install the correct Python version, and resolve all dependencies. If your IDE/editor does not automatically detect the environment, you can run:

```bash
source .venv/bin/activate # Linux/macOS
.venv\Scripts\Activate.ps1 # Windows PowerShell
```

to point your shell towards the correct environment.

### Building the project

SymbolicDSGE uses `setup.py` to build the project. `uv` will automatically attempt to build when you first sync. Note that this might fail due to specific toolchain expectations of SymbolicDSGE. The build process will raise informative errors with install command suggestions when it can't find some tools or libraries. Specifically, `clang-cl` (LLVM) is required on Windows and macOS also uses `brew` LLVM instead of the system `clang`. You can check if you have a compatible and discoverable toolchain by running the following command:

```bash
uv run --no-project python -m toolchain  # through uv
python -m toolchain  # directly
```

The above command does not require any dependencies beyond Python itself and will report all issues instead of failing at the first one. With a compatible toolchain, you can build the project locally using:

```bash
uv run setup.py build_ext --inplace --force
```

Adding `--force` makes `setup.py` rebuild even if it can't detect a change in the source files. For SymbolicDSGE many source level changes do not make it into the detection logic and `--force` is a practical necessity.

### Pre-commit checks

We ship a pre-commit stack that focuses on formatting, linting, and type checking. It is strongly recommended to make use of the hooks by running the following command in the terminal:

```bash
uv run pre-commit install
```

The installed hook sequence will include the following checks:

- Format your code with `black`
- Run a type check with `mypy`
- Run `cython-lint` on all Cython files
- Fix Cython quote markers to use double quotes
- Check that all files carry SPDX license headers and/or REUSE associations
- Fix EOF trailing newlines
- Fix whitespace issues

This sequence will run on every commit and commits will fail if any of the checks fail.
`black`, Cython quotes, EOF, and whitespace issues will be automatically fixed after the initial failure.

### Native code contributions

SymbolicDSGE maintains a native C + Cython backend handling numerical kernels. The routines are implemented in C, while Cython handles orchestration and memory management. Specifically, there's one strict convention of SymbolicDSGE's C code: __No allocations are made in C__. We primarily use `numpy` as an allocator and pass the allocated buffers to C as pointers. Scratch buffers also come from `numpy` and we use the `arena_size` type to have C functions communicate their scratch requirements to the Cython side.

Following this pattern, buffer lifecycles and allocation error handling are completely abstracted away from C. Apart from indexing bugs, a mistake in size specifications is the only way to cause an over/under-allocation related bug in C.

Conventions and guidelines of native code are also documented separately in more detail. Make sure to read [`./SymbolicDSGE/_ckernels/README.md`](https://github.com/SymbolicDSGE/SymbolicDSGE/blob/main/SymbolicDSGE/_ckernels/README.md) for more information if you plan to contribute to the native codebase.

### Tests

We ship a test suite with `pytest` located in the `./tests` directory.
The complete test suite is run on every pull request, but you can also locally ensure that the suite is passing.

As you add/change code, some pre-existing tests may naturally become outdated or obsolete. In such cases, mention it in the pull request and we can decide whether the tests should be updated as part of the PR.

If you're adding uncovered code, you should also add tests alongside the code contribution.
We use the `pytest-cov` plugin to track test coverage and you can run the test stack with the following command to see how much of your code is covered:

```bash
uv run pytest -n auto --cov=SymbolicDSGE.path.to.module --cov-report=term-missing
```

`--cov` will run coverage for the specified module, and `--cov-report=term-missing` will print the uncovered lines per selected file to the terminal.
