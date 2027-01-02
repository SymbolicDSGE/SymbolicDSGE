# SPDX-FileCopyrightText: 2026 Ege Güney Kıymaç
#
# SPDX-License-Identifier: MIT

"""Surface tests for the top-level user-facing bundle API.

Covers the :meth:`SolvedModel.to_bundle_builder` / :meth:`save_sdsge`
shortcuts and the re-exports at ``SymbolicDSGE`` root (``load_bundle`` /
``BundleBuilder`` / ``LoadedBundle``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import SymbolicDSGE
from SymbolicDSGE import (
    BundleBuilder,
    load_bundle,
    parse_config,
    solve_model,
)
from SymbolicDSGE.bundle import LoadedBundle
from SymbolicDSGE.core.config_emitter import emit_config_yaml
from SymbolicDSGE.core.solved_model import SecondOrderSolvedModel


def test_top_level_exports_are_importable() -> None:
    assert SymbolicDSGE.load_bundle is load_bundle
    assert SymbolicDSGE.BundleBuilder is BundleBuilder


def test_save_sdsge_round_trips_via_load_bundle(tmp_path: Path, solved_test) -> None:
    solved = solved_test
    target = solved.save_sdsge(tmp_path / "model.sdsge")
    loaded = load_bundle(target)
    assert isinstance(loaded, LoadedBundle)
    assert loaded.models["reference"] is not None
    # Re-solved model is usable.
    assert loaded.models["reference"].sim(5).X.shape[0] == 5


def test_to_bundle_builder_returns_chainable_builder(
    tmp_path: Path, solved_test
) -> None:
    solved = solved_test
    builder = solved.to_bundle_builder(created_by="api-test")
    assert isinstance(builder, BundleBuilder)
    target = builder.write(tmp_path / "chained.sdsge")
    loaded = load_bundle(target)
    assert loaded.manifest.created_by == "api-test"
    assert loaded.models["reference"] is not None


def test_save_sdsge_accepts_a_config_with_no_parse_history(
    tmp_path: Path, solved_test
) -> None:
    target = solved_test.save_sdsge(tmp_path / "emitted.sdsge")
    loaded = load_bundle(target)
    member = loaded.manifest.model_member("reference")
    assert member is not None

    from SymbolicDSGE.bundle.container import BundleArchive

    archive = BundleArchive.open(target)
    assert archive.read_text(member.path) == emit_config_yaml(solved_test.config)


def test_save_sdsge_keeps_the_solved_order_and_steady_state(
    tmp_path: Path, solved_multishock
) -> None:
    loaded = load_bundle(solved_multishock.save_sdsge(tmp_path / "o2.sdsge"))
    layout = solved_multishock.compiled.layout
    ss = solved_multishock.policy.steady_state

    member = loaded.manifest.model_member("reference")
    assert member is not None
    # The model mints d_lag1, which takes its seed from d.
    assert member.options == {
        "order": 2,
        "ss_seed": {name: ss[layout.idx[name]] for name in layout.declared_names},
    }

    model = loaded.models["reference"]
    assert isinstance(model, SecondOrderSolvedModel)
    np.testing.assert_allclose(model.policy.steady_state, ss)


def test_save_sdsge_keeps_a_seeded_steady_state(
    tmp_path: Path, multiple_ss_test_model_path
) -> None:
    config = parse_config(multiple_ss_test_model_path)
    with pytest.warns(UserWarning, match="Blanchard-Kahn"):
        unseeded = solve_model(config)
    solved = solve_model(config, ss_seed={"x": -0.9})
    idx = solved.compiled.layout.idx["x"]
    assert unseeded.policy.steady_state[idx] == pytest.approx(0.0)
    assert solved.policy.steady_state[idx] == pytest.approx(-1.0)

    loaded = load_bundle(solved.save_sdsge(tmp_path / "seeded.sdsge"))
    model = loaded.models["reference"]
    assert model.is_determinate
    np.testing.assert_allclose(model.policy.steady_state, solved.policy.steady_state)
