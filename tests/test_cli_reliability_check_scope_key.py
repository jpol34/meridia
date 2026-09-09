"""Phase 5.0 (docs/ROADMAP.md): `meridia reliability-check --scope-key` override validation.

The override must not simply swap which archive row gets looked up while a different manifest is
loaded alongside it -- its manifest_hash component must match `_hash_manifest(manifest)` for the
manifest actually loaded at this call site, or the command hard-errors."""

from __future__ import annotations

from datetime import UTC, datetime

from typer.testing import CliRunner

from meridia.cli.main import app
from meridia.data.dataset_manifest import DatasetManifest, DatasetStarEntry
from meridia.data.splits import SplitName, SplitRatios
from meridia.evolution.funnel import load_funnel_config
from meridia.evolution.loop import scope_key_for
from meridia.evolution.store import EvolutionStore

runner = CliRunner()


def _manifest_path(tmp_path):
    entries = [
        DatasetStarEntry(
            tic_id=f"v{i}", sector=1, resolved_sector=1, split=SplitName.VALIDATION, status="ok"
        )
        for i in range(2)
    ]
    manifest = DatasetManifest(
        dataset_name="test",
        config_path="c.yaml",
        seed=1,
        split_ratios=SplitRatios(),
        created_at=datetime.now(UTC),
        entries=entries,
    )
    path = tmp_path / "manifest.json"
    manifest.save(path)
    return manifest, path


def _cache_dir(tmp_path):
    cache_dir = tmp_path / "cache"
    (cache_dir / "experiments").mkdir(parents=True)
    store = EvolutionStore(cache_dir / "experiments" / "evolve.db")
    store.init_schema()
    store.close()
    return cache_dir


def test_reliability_check_help_mentions_scope_key_override():
    result = runner.invoke(app, ["reliability-check", "--help"])
    assert result.exit_code == 0
    assert "--scope-key" in result.output


def test_reliability_check_scope_key_override_with_wrong_manifest_hash_hard_errors(tmp_path):
    manifest, manifest_path = _manifest_path(tmp_path)
    cache_dir = _cache_dir(tmp_path)

    bad_override = "not-the-real-manifest-hash:somefunnelhash:42"
    result = runner.invoke(
        app,
        [
            "reliability-check",
            "--dataset-manifest",
            str(manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--scope-key",
            bad_override,
        ],
    )
    assert result.exit_code == 1
    assert "does not match" in result.output
    assert "Refusing" in result.output


def test_reliability_check_scope_key_override_with_correct_manifest_hash_proceeds(
    tmp_path, monkeypatch
):
    """A correctly-derived manifest_hash component must be accepted -- the override exists so a
    caller can target a specific scope directly, not just so it can always be rejected."""
    manifest, manifest_path = _manifest_path(tmp_path)
    cache_dir = _cache_dir(tmp_path)
    funnel_config = load_funnel_config("configs/funnel.yaml")
    real_scope_key = scope_key_for(manifest, funnel_config, seed=42)

    calls = []

    def fake_run_reliability_check(*args, **kwargs):
        calls.append((args, kwargs))
        return None  # "no sampleable entries" -- short-circuits before any real battery work

    import meridia.evaluation.reliability_check as reliability_check_module

    monkeypatch.setattr(
        reliability_check_module, "run_reliability_check", fake_run_reliability_check
    )

    result = runner.invoke(
        app,
        [
            "reliability-check",
            "--dataset-manifest",
            str(manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--seed",
            "42",
            "--scope-key",
            real_scope_key,
        ],
    )
    assert result.exit_code == 0, result.output
    assert real_scope_key in result.output
    assert len(calls) == 1
    assert calls[0][0][1] == real_scope_key  # scope_key passed through unchanged


def test_reliability_check_without_override_uses_derived_scope_key(tmp_path, monkeypatch):
    manifest, manifest_path = _manifest_path(tmp_path)
    cache_dir = _cache_dir(tmp_path)
    funnel_config = load_funnel_config("configs/funnel.yaml")
    expected_scope_key = scope_key_for(manifest, funnel_config, seed=42)

    import meridia.evaluation.reliability_check as reliability_check_module

    monkeypatch.setattr(reliability_check_module, "run_reliability_check", lambda *a, **kw: None)

    result = runner.invoke(
        app,
        [
            "reliability-check",
            "--dataset-manifest",
            str(manifest_path),
            "--cache-dir",
            str(cache_dir),
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output
    assert expected_scope_key in result.output
