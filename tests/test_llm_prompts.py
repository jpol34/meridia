from __future__ import annotations

import re

from meridia.evolution.failure_artifacts import FailureArtifact
from meridia.evolution.fitness import ConcreteMiss
from meridia.llm.prompts import (
    _CEILING_CITED_N,
    _MIN_OBSERVED_TRANSITS,
    _REGIME_FACTS_PARAGRAPH,
    _REPAIR_SUFFIX,
    DOMAIN_SCIENCE_BLOCK,
    PIPELINE_SKELETON_BLOCK,
    SYSTEM_PROMPT,
    build_generation_prompt,
    build_program_block,
    build_system_prompt,
    build_validation_repair_message,
    extract_approach,
    extract_hypothesis_and_code,
)
from meridia.sandbox.validate import (
    ALLOWED_IMPORT_ROOTS,
    STDLIB_DENYLIST,
    THIRD_PARTY_ALLOWED,
    validate_candidate_source,
)


def test_regime_facts_paragraph_pins_transit_count_and_ceiling_constants():
    """Regression pin: Phase 5.5-E previously rewrote this paragraph to match a buggy sampler
    (periods [2,10] days, transits 'guaranteed >= 2'), which was backwards -- the sampler was
    wrong, not the prompt. Guard the reverted facts so this can't drift a third time."""
    assert _MIN_OBSERVED_TRANSITS == 1
    assert _CEILING_CITED_N == 2
    # The two constants must stay independent: the 50-60% ceiling is an N=2 literature figure and
    # must not silently track _MIN_OBSERVED_TRANSITS if that constant changes again.
    assert _MIN_OBSERVED_TRANSITS != _CEILING_CITED_N

    assert "as few as 1" in _REGIME_FACTS_PARAGRAPH
    assert "guaranteed minimum" not in _REGIME_FACTS_PARAGRAPH
    assert "completeness ceiling for N=2" in _REGIME_FACTS_PARAGRAPH


def test_build_program_block_includes_pauc_gate_note_when_provided():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.459,
        None,
        None,
        pauc_gate_note="this idea was blocked from becoming champion for X reason.",
    )
    assert "NOTE: this idea was blocked from becoming champion for X reason." in block


def test_build_program_block_omits_note_when_absent():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
    )
    assert "NOTE:" not in block


def test_build_program_block_fitness_line_wording_does_not_mention_false_positive_rate():
    """Phase 1.2 (docs/phase1_plan_draft.md section 1.2): the fitness line's parenthetical was
    reworded away from 'recall at matched false-positive rate' -- wording that invites confusion
    with pAUC, the new score-contrast metric this PR adds visibility for."""
    block = build_program_block("PARENT program", "DETECTOR = None", "an idea", 0.3, None, None)
    assert "false-positive rate" not in block
    assert "F(q) -- thresholded weak/moderate recall at own tau_q" in block


def test_build_program_block_pauc_tau_line_present_when_both_supplied():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        pauc=0.312,
        tau=12.31,
        q=0.10,
    )
    assert "Score-contrast pAUC(q=0.10): 0.312" in block
    assert "chance floor 0.05" in block
    assert "perfect 1.00" in block
    assert "tau_q = 12.31" in block


def test_build_program_block_pauc_tau_line_absent_when_either_missing():
    """Back-compat: omitting pauc/tau (the default) renders nothing new -- existing callers/tests
    are unaffected."""
    block_neither = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None
    )
    assert "Score-contrast pAUC" not in block_neither
    assert "own detection threshold tau_q" not in block_neither

    block_pauc_only = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, pauc=0.5
    )
    assert "Score-contrast pAUC" not in block_pauc_only

    block_tau_only = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, tau=10.0
    )
    assert "own detection threshold tau_q" not in block_tau_only


def test_build_program_block_control_summary_renders_alongside_pauc_tau():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        pauc=0.312,
        tau=12.31,
        q=0.10,
        control_score_summary={
            "n": 368,
            "median": 8.1,
            "p90": 12.3,
            "max": 15.0,
            "n_no_candidate": 4,
        },
    )
    assert "control scores: n=368, median 8.1, p90 12.3, max 15.0" in block
    assert "no-candidate 4" in block


def test_build_program_block_control_summary_ignored_without_pauc_tau():
    """A control_score_summary supplied without pauc/tau must not render on its own -- the
    summary line is only meaningful alongside the pauc/tau line it annotates."""
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        control_score_summary={"n": 10, "median": 1.0, "p90": 2.0, "max": 3.0, "n_no_candidate": 0},
    )
    assert "control scores" not in block


# --- Phase 1.1: concrete_misses rendering -------------------------------------------------------


def test_build_program_block_concrete_misses_none_or_empty_renders_nothing():
    block_none = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, concrete_misses=None
    )
    assert "Specific cases this program misses" not in block_none

    block_empty = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, concrete_misses=[]
    )
    assert "Specific cases this program misses" not in block_empty


def test_build_program_block_concrete_misses_renders_nominal_depth_wording():
    """A.6 (docs/phase1_plan_review.md): the rendered line must say 'nominal depth', never bare
    'depth' -- a grazing-transit injection's true observed depth is shallower than (Rp/Rs)^2."""
    misses = [
        ConcreteMiss(
            tic_id="1234567",
            seed=3,
            case="weak",
            kind="below_own_threshold",
            nominal_depth_ppm=310.0,
            true_period_days=7.42,
            recovered_period_days=7.42,
            period_ratio=1.0,
            top_score=9.8,
            tau=12.3,
            status="exact",
        ),
        ConcreteMiss(
            tic_id="2345678",
            seed=1,
            case="weak",
            kind="wrong_period",
            nominal_depth_ppm=280.0,
            true_period_days=5.02,
            recovered_period_days=7.53,
            period_ratio=1.5,
            top_score=15.0,
            tau=12.3,
            status="not_recovered",
        ),
        ConcreteMiss(
            tic_id="4567890",
            seed=4,
            case="weak",
            kind="no_candidate",
            nominal_depth_ppm=250.0,
            true_period_days=13.1,
            recovered_period_days=None,
            period_ratio=None,
            top_score=None,
            tau=12.3,
            status=None,
        ),
        ConcreteMiss(
            tic_id="5678901",
            seed=1,
            case="moderate",
            kind="crashed",
            nominal_depth_ppm=700.0,
            true_period_days=3.0,
            recovered_period_days=None,
            period_ratio=None,
            top_score=None,
            tau=12.3,
            status=None,
        ),
    ]
    block = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, concrete_misses=misses
    )
    assert "Specific cases this program misses" in block
    assert "tau_q=12.30" in block
    assert "nominal depth 310 ppm" in block
    assert "depth 310 ppm" in block and "nominal depth 310 ppm" in block
    assert "FOUND-BUT-BELOW-THRESHOLD" in block
    assert "WRONG PERIOD" in block
    assert "ratio 1.50" in block
    assert "NO CANDIDATE" in block
    assert "CRASHED" in block
    # Never bare "depth NNN ppm" without the "nominal" qualifier.
    assert re.search(r"(?<!nominal )depth \d+ ppm", block) is None


# --- 1.3: failure_artifacts -------------------------------------------------------------------


def test_build_program_block_failure_artifacts_absent_renders_nothing():
    """Back-compat: `failure_artifacts=None`/`[]` (the default) renders nothing new."""
    block_default = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None
    )
    block_empty = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None, failure_artifacts=[]
    )
    assert "Recent failed attempts" not in block_default
    assert "Recent failed attempts" not in block_empty


def test_build_program_block_failure_artifacts_renders_when_present():
    artifact = FailureArtifact(
        candidate_id=57,
        generation=3,
        parent_id=12,
        hypothesis="vectorised matched filter over a duration grid",
        stage="stage1",
        kind="timeout",
        error="crashed on stage1 smoke test: TIC 1234567/weak/seed0: sandbox timed out",
        stderr_tail=None,
        recall_score=None,
    )
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        failure_artifacts=[artifact],
    )
    assert "Recent failed attempts" in block
    assert "candidate 57 (gen 3) TIMEOUT at stage1" in block
    assert "sandbox timed out" in block


# --- 5.5-A: diagnostic_metadata_notes -----------------------------------------------------------


def test_build_program_block_diagnostic_metadata_notes_none_or_empty_renders_nothing():
    block_default = build_program_block(
        "PARENT program", "DETECTOR = None", "an idea", 0.3, None, None
    )
    block_empty = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        diagnostic_metadata_notes=[],
    )
    assert "Detector-reported diagnostic metadata" not in block_default
    assert "Detector-reported diagnostic metadata" not in block_empty


def test_build_program_block_diagnostic_metadata_notes_renders_when_present():
    block = build_program_block(
        "PARENT program",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        diagnostic_metadata_notes=["TIC T1 easy seed 1: FALLBACK=True; reason='grid_defaults'"],
    )
    assert "Detector-reported diagnostic metadata from stage3 runs:" in block
    assert "- TIC T1 easy seed 1: FALLBACK=True; reason='grid_defaults'" in block


# --- 1.5: build_system_prompt / DOMAIN_SCIENCE_BLOCK -----------------------------------------


def test_build_system_prompt_false_is_byte_identical_to_system_prompt():
    assert build_system_prompt(False) == SYSTEM_PROMPT
    assert build_system_prompt() == SYSTEM_PROMPT


def test_build_system_prompt_true_appends_domain_science_block():
    full = build_system_prompt(True)
    assert full.startswith(SYSTEM_PROMPT)
    assert DOMAIN_SCIENCE_BLOCK in full
    assert full == SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK


def test_domain_science_block_is_within_rough_token_budget():
    # Crude token proxy (no real tokenizer call in a unit test): ~3.5 chars/token is a standard
    # rough-of-thumb for English/code-mixed text. Guards against uncontrolled content creep;
    # the plan's target is ~1,200-1,800 tokens, hard ceiling ~2,000.
    approx_tokens = len(DOMAIN_SCIENCE_BLOCK) / 3.5
    assert approx_tokens < 2000, f"DOMAIN_SCIENCE_BLOCK ~{approx_tokens:.0f} tokens, expected <2000"


# --- 1.5.3: allowlist-sentence <-> validate.py consistency ------------------------------------

# Modules the SYSTEM_PROMPT sentence names explicitly as ALLOWED or DENIED. Kept here (not parsed
# out of the prose) so this test fails loudly -- rather than silently passing -- the moment either
# the sentence's wording or this list drifts from the other.
_SENTENCE_NAMES_ALLOWED = {
    "numpy",
    "scipy",
    "astropy",
    "sklearn",
    "pandas",
    "meridia",
    "math",
    "itertools",
    "collections",
    "functools",
    "dataclasses",
    "typing",
    "time",
    "random",
    "heapq",
    "statistics",
    "bisect",
    "enum",
    "warnings",
    "array",
}
_SENTENCE_NAMES_DENIED = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "io",
    "urllib",
    "pickle",
    "threading",
    "multiprocessing",
}


def test_allowlist_sentence_matches_validate_py():
    # "meridia" is checked separately below -- Phase 4.2 gave it its own full-dotted-path check
    # (MERIDIA_ALLOWED_MODULES/_meridia_import_allowed in validate.py) instead of root-only
    # ALLOWED_IMPORT_ROOTS/THIRD_PARTY_ALLOWED membership, precisely because root-only matching for
    # "meridia" was the confirmed sandbox escape this phase fixed (`import meridia.sandbox.worker`
    # passing Stage 0). It's still named in the SYSTEM_PROMPT sentence (candidates do legitimately
    # import `meridia.detectors.base`), just verified through a different mechanism now.
    for name in _SENTENCE_NAMES_ALLOWED - {"meridia"}:
        assert name in ALLOWED_IMPORT_ROOTS, (
            f"SYSTEM_PROMPT names {name!r} as allowed but it is not in "
            "sandbox.validate.ALLOWED_IMPORT_ROOTS"
        )
    for name in _SENTENCE_NAMES_DENIED:
        assert name in STDLIB_DENYLIST, (
            f"SYSTEM_PROMPT names {name!r} as denied but it is not in "
            "sandbox.validate.STDLIB_DENYLIST"
        )
        assert name not in ALLOWED_IMPORT_ROOTS

    # The named third-party libraries are literally covered by THIRD_PARTY_ALLOWED (not merely
    # importable stdlib roots of the same name). "meridia" is deliberately NOT in
    # THIRD_PARTY_ALLOWED (see above) -- instead confirm the one import candidates actually need
    # (`meridia.detectors.base`, per the sentence's own promise) passes Stage 0, while the module
    # that produced the confirmed escape does not.
    for name in ("numpy", "scipy", "astropy", "sklearn", "pandas"):
        assert name in THIRD_PARTY_ALLOWED
    assert "meridia" not in THIRD_PARTY_ALLOWED
    assert (
        validate_candidate_source(
            "from meridia.detectors.base import Candidate, DetectionResult\nDETECTOR = None\n"
        )
        == []
    )
    assert validate_candidate_source("import meridia.sandbox.worker\nDETECTOR = None\n") != []

    # Every named-allowed module is actually named in the sentence text, and vice versa for a
    # representative sample -- catches a copy/paste edit that changes the prose but not this list.
    for name in _SENTENCE_NAMES_ALLOWED - {"meridia"}:
        assert name in SYSTEM_PROMPT
    for name in _SENTENCE_NAMES_DENIED:
        assert name in SYSTEM_PROMPT


# --- 1.5.4: TLS tripwire -----------------------------------------------------------------------

# Corrected per docs/phase1_plan_review.md item A.4: the draft's chi-landscape regex was missing
# the letter 's' and so never matched "chi-squared landscape"; this version matches across up to
# 12 intervening characters instead of a tight character class. `trapezoid` and
# `flat[\s-]*model` are added because tls_like.py's actual delta over BLS is a "smoothed-trapezoid
# ... Delta-chi-squared against a flat model" (tls_like.py's own module docstring).
#
# 2026-09-09: docs/ENDPOINT.md's primary reference is now the REAL transitleastsquares package
# (detectors/reference/tls_reference.py), not just tls_like.py's hand-rolled approximation -- the
# list below also covers the real package's own terminology and authors, not only the technique
# tls_like.py happens to approximate. Confirmed via grep against src/meridia/llm/ (2026-09-09):
# none of SDE/"signal detection efficiency"/Heller/Ofir/transitleastsquares appear in any current
# prompt string, so these additions pass immediately and are pinned here as a tripwire against a
# future prompt edit reintroducing them.
_TLS_TRIPWIRE = [
    re.compile(r"\bTLS\b", re.IGNORECASE),
    re.compile(r"transit[\s-]*least[\s-]*squares", re.IGNORECASE),
    re.compile(r"limb[\s_-]*darken", re.IGNORECASE),
    re.compile(r"\bClaret\b", re.IGNORECASE),
    re.compile(r"Mandel", re.IGNORECASE),
    re.compile(r"\bAgol\b", re.IGNORECASE),
    re.compile(r"quadratic[\s-]+limb", re.IGNORECASE),
    re.compile(r"smoothstep", re.IGNORECASE),
    re.compile(r"rounded[\s-]+shoulders", re.IGNORECASE),
    re.compile(r"\bHippke\b", re.IGNORECASE),
    re.compile(r"(chi|χ)[^\n]{0,12}(landscape|surface)", re.IGNORECASE),
    re.compile(r"template[\s-]*(fit|refit|bank)", re.IGNORECASE),
    re.compile(r"trapezoid", re.IGNORECASE),
    re.compile(r"flat[\s-]*model", re.IGNORECASE),
    # Real-TLS-specific additions (2026-09-09):
    re.compile(r"\bSDE\b"),  # case-SENSITIVE deliberately -- lowercase "sde" is not a term of art
    re.compile(r"signal[\s-]*detection[\s-]*efficiency", re.IGNORECASE),
    re.compile(r"\bHeller\b", re.IGNORECASE),  # Hippke & Heller 2019, co-author
    re.compile(r"transitleastsquares", re.IGNORECASE),  # the package/import name itself
    re.compile(r"\bOfir\b", re.IGNORECASE),  # TLS's optimal period-grid method citation
]


def _assert_clean(text: str, label: str) -> None:
    for pattern in _TLS_TRIPWIRE:
        match = pattern.search(text)
        assert match is None, (
            f"{label} matched forbidden TLS-vocabulary pattern {pattern.pattern!r}: {match.group(0)!r}"
        )


def test_prompt_scaffolding_never_names_tls():
    _assert_clean(build_system_prompt(True), "build_system_prompt(True)")
    _assert_clean(build_system_prompt(False), "build_system_prompt(False)")
    _assert_clean(
        build_system_prompt(False, include_pipeline_skeleton_block=True),
        "build_system_prompt(include_pipeline_skeleton_block=True)",
    )
    _assert_clean(
        build_system_prompt(True, include_pipeline_skeleton_block=True),
        "build_system_prompt(both blocks on)",
    )
    _assert_clean(DOMAIN_SCIENCE_BLOCK, "DOMAIN_SCIENCE_BLOCK")
    _assert_clean(PIPELINE_SKELETON_BLOCK, "PIPELINE_SKELETON_BLOCK")
    _assert_clean(_REPAIR_SUFFIX, "_REPAIR_SUFFIX")
    _assert_clean(
        build_validation_repair_message(["some placeholder violation"]),
        "build_validation_repair_message",
    )
    _assert_clean(
        build_program_block("PARENT", "DETECTOR = None", "an idea", 0.0, None, None),
        "build_program_block (no gate note)",
    )
    _assert_clean(
        build_program_block(
            "PARENT",
            "DETECTOR = None",
            "an idea",
            0.0,
            None,
            None,
            pauc_gate_note="was gated at insertion",
        ),
        "build_program_block (with gate note)",
    )
    from meridia.evolution.fitness import ConcreteMiss

    _assert_clean(
        build_program_block(
            "PARENT",
            "DETECTOR = None",
            "an idea",
            0.0,
            None,
            None,
            # One miss per MISS_KIND_STAGE_HINT entry with a non-None hint ("detrend/search",
            # "search", "combine/calibrate") -- exercises every distinct "[likely stage: ...]"
            # string the tripwire needs to cover, not just one.
            concrete_misses=[
                ConcreteMiss(
                    tic_id="1",
                    seed=0,
                    case="weak",
                    kind="no_candidate",
                    nominal_depth_ppm=100.0,
                    true_period_days=1.0,
                    recovered_period_days=None,
                    period_ratio=None,
                    top_score=None,
                    tau=1.0,
                    status=None,
                ),
                ConcreteMiss(
                    tic_id="2",
                    seed=0,
                    case="weak",
                    kind="wrong_period",
                    nominal_depth_ppm=100.0,
                    true_period_days=1.0,
                    recovered_period_days=1.5,
                    period_ratio=1.5,
                    top_score=5.0,
                    tau=1.0,
                    status="not_recovered",
                ),
                ConcreteMiss(
                    tic_id="3",
                    seed=0,
                    case="weak",
                    kind="below_own_threshold",
                    nominal_depth_ppm=100.0,
                    true_period_days=1.0,
                    recovered_period_days=1.0,
                    period_ratio=1.0,
                    top_score=0.5,
                    tau=1.0,
                    status="exact",
                ),
                ConcreteMiss(
                    tic_id="4",
                    seed=0,
                    case="weak",
                    kind="crashed",
                    nominal_depth_ppm=100.0,
                    true_period_days=1.0,
                    recovered_period_days=None,
                    period_ratio=None,
                    top_score=None,
                    tau=1.0,
                    status=None,
                ),
            ],
            stage_hints=True,
        ),
        "build_program_block (stage_hints=True)",
    )
    for diverge in (False, True):
        cached_prefix, rest = build_generation_prompt(
            "PARENT",
            "",
            "- F=0.0",
            "$0",
            diverge=diverge,
        )
        _assert_clean(cached_prefix, f"build_generation_prompt cached_prefix (diverge={diverge})")
        _assert_clean(rest, f"build_generation_prompt rest (diverge={diverge})")


def test_prompts_module_never_imports_tls_correlation():
    """Phase A (docs/ROADMAP.md) quarantine gap: `_TLS_TRIPWIRE` above is vocabulary-only regex --
    it cannot catch a bare numeric leak (a TLS-derived float threaded into a prompt with no
    TLS-labeled text attached). This is the PRIMARY defense against that: a structural,
    source-level check that `src/meridia/llm/prompts.py` never imports
    `meridia.evolution.tls_correlation` at all -- catching a careless future edit (e.g. threading a
    TLS-correlation number into `build_program_block`'s `diagnostic_metadata_notes` parameter)
    earlier and more robustly than scanning rendered output after the fact.

    KNOWN RESIDUAL GAP (documented, not closeable by static analysis -- see
    `tls_correlation.py`'s module docstring and the comments at `evolution/loop.py`'s three
    `_diagnostic_metadata_notes` construction sites): `diagnostic_metadata_notes` is fed
    PRE-FORMATTED strings built in `loop.py`. A future edit could format a `tls_correlation`-
    derived tau into a plain string and pass it through that list without `prompts.py` ever
    importing `tls_correlation` by name -- this AST check does not, and structurally cannot, catch
    that, since the string crosses the module boundary as inert data, not an import. This is a
    genuine, accepted residual risk, not a false sense of closure."""
    import ast
    import inspect

    from meridia.llm import prompts as prompts_module

    source = inspect.getsource(prompts_module)
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    assert not any("tls_correlation" in name for name in imported_modules), (
        f"prompts.py must never import meridia.evolution.tls_correlation -- found: "
        f"{[n for n in imported_modules if 'tls_correlation' in n]}"
    )


def test_prompts_module_never_imports_quality_gaps():
    """Sibling to `test_prompts_module_never_imports_tls_correlation` above, for the quality-gap
    diagnostic (`data/quality_gaps.py`) -- same quarantine invariant, same structural (AST
    import-check) defense, and the same documented residual gap (a pre-formatted string crossing
    the module boundary as inert data, which this check cannot catch): see
    `quality_gaps.py`'s module docstring."""
    import ast
    import inspect

    from meridia.llm import prompts as prompts_module

    source = inspect.getsource(prompts_module)
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    assert not any("quality_gaps" in name for name in imported_modules), (
        f"prompts.py must never import meridia.data.quality_gaps -- found: "
        f"{[n for n in imported_modules if 'quality_gaps' in n]}"
    )


def test_prompts_module_never_imports_gap_recall_impact():
    """Sibling to `test_prompts_module_never_imports_tls_correlation`/
    `test_prompts_module_never_imports_quality_gaps` above, for the gap-recall-impact offline
    analysis tool (`evolution/gap_recall_impact.py`, follow-up to PR #110's quality-gap
    diagnostic) -- same quarantine invariant, same structural (AST import-check) defense, and the
    same documented residual gap (a pre-formatted string crossing the module boundary as inert
    data, which this check cannot catch): see `gap_recall_impact.py`'s module docstring."""
    import ast
    import inspect

    from meridia.llm import prompts as prompts_module

    source = inspect.getsource(prompts_module)
    tree = ast.parse(source)
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)

    assert not any("gap_recall_impact" in name for name in imported_modules), (
        f"prompts.py must never import meridia.evolution.gap_recall_impact -- found: "
        f"{[n for n in imported_modules if 'gap_recall_impact' in n]}"
    )


def test_prompt_functions_never_take_a_tls_correlation_or_bare_tau_rho_parameter():
    """Signature-level companion to the import-check above: none of `build_program_block`/
    `build_generation_prompt`/`build_system_prompt`'s parameters may be named or typed for a
    `TlsCorrelationStats` or a bare tau/rho value -- `tau`/`q` already exist on
    `build_program_block` for the UNRELATED F(q) matched-FPR threshold (fitness.py), which this
    test must not false-positive on, so it checks for TLS-CORRELATION-specific names/annotations,
    not those existing params."""
    import inspect

    forbidden_name_substrings = ("tls_correlation", "kendall", "spearman", "rho")
    for fn in (build_program_block, build_generation_prompt, build_system_prompt):
        sig = inspect.signature(fn)
        for name, param in sig.parameters.items():
            lowered = name.lower()
            assert not any(s in lowered for s in forbidden_name_substrings), (
                f"{fn.__name__} has a TLS-correlation-shaped parameter: {name!r}"
            )
            annotation = param.annotation
            annotation_text = "" if annotation is inspect.Parameter.empty else str(annotation)
            assert "TlsCorrelationStats" not in annotation_text, (
                f"{fn.__name__}'s {name!r} parameter is typed for TlsCorrelationStats"
            )


def test_build_generation_prompt_direction_defaults_to_omitted():
    """Back-compat: every call site that predates Phase 2.1's `direction` param (and every
    byte-identity test against flag-off output) must see no change."""
    _cached_prefix, rest_without = build_generation_prompt("PARENT", "", "- F=0.0", "$0")
    _cached_prefix2, rest_with_none = build_generation_prompt(
        "PARENT", "", "- F=0.0", "$0", direction=None
    )
    assert rest_without == rest_with_none
    assert "Assigned direction" not in rest_without


def test_build_generation_prompt_renders_direction_in_rest_not_cached_prefix():
    """Direction differs per slot by construction (llm/directions.py's rotation) -- it must land
    in `rest` (per-slot content), never `cached_prefix` (shared, cache-control-breakpointed across
    a generation's concurrent siblings), or per-slot content would leak into the shared cache
    key/content and defeat the whole point of a per-slot instruction."""
    cached_prefix, rest = build_generation_prompt(
        "PARENT", "", "- F=0.0", "$0", direction="AXIS: whitening -- do the whitening thing."
    )
    assert "AXIS: whitening -- do the whitening thing." in rest
    assert "AXIS: whitening -- do the whitening thing." not in cached_prefix


# --- Phase 3 (docs/ROADMAP.md 3.1): <approach> tag / PIPELINE_SKELETON_BLOCK / stage_hints -----


def test_extract_approach_well_formed_tag():
    text = "<hypothesis>an idea</hypothesis>\n<approach>search</approach>\n```python\nX=1\n```"
    assert extract_approach(text) == "search"


def test_extract_approach_case_insensitive_and_whitespace_tolerant():
    text = "<APPROACH>\n  detrend  \n</APPROACH>"
    assert extract_approach(text) == "detrend"


def test_extract_approach_missing_tag_returns_none():
    text = "<hypothesis>an idea</hypothesis>\n```python\nX=1\n```"
    assert extract_approach(text) is None


def test_extract_approach_empty_tag_returns_none():
    text = "<hypothesis>an idea</hypothesis>\n<approach></approach>\n```python\nX=1\n```"
    assert extract_approach(text) is None
    text_whitespace_only = (
        "<hypothesis>an idea</hypothesis>\n<approach>   </approach>\n```python\nX=1\n```"
    )
    assert extract_approach(text_whitespace_only) is None


def test_extract_approach_garbage_body_still_extracted_raw():
    """extract_approach is a pure string extractor -- normalization to one of APPROACH_AXES is
    llm/directions.py::normalize_approach_axis's job, not this function's."""
    text = "<hypothesis>an idea</hypothesis>\n<approach>blah blah nonsense</approach>\n```python\nX=1\n```"
    assert extract_approach(text) == "blah blah nonsense"


def test_extract_hypothesis_and_code_unaffected_by_approach_tag_presence():
    """Adding/removing an <approach> tag must never change extract_hypothesis_and_code's own
    parsing -- the two extractors are deliberately independent."""
    with_approach = (
        "<hypothesis>an idea</hypothesis>\n<approach>search</approach>\n"
        "```python\nDETECTOR = None\n```"
    )
    without_approach = "<hypothesis>an idea</hypothesis>\n```python\nDETECTOR = None\n```"
    assert extract_hypothesis_and_code(with_approach) == ("an idea", "DETECTOR = None")
    assert extract_hypothesis_and_code(without_approach) == ("an idea", "DETECTOR = None")


def test_reply_missing_approach_tag_still_parses_end_to_end_regression():
    """Regression: a well-formed reply that simply omits <approach> (e.g. an older model reply, or
    one the LLM garbled) must still parse successfully -- no new failure mode from adding this
    tag. extract_approach returns None; the caller folds that to UNSPECIFIED_AXIS, never a
    rejection or a repair retry."""
    text = "<hypothesis>an idea</hypothesis>\n```python\nDETECTOR = None\n```"
    assert extract_hypothesis_and_code(text) is not None
    assert extract_approach(text) is None


def test_build_system_prompt_pipeline_skeleton_false_is_byte_identical_to_domain_default():
    """`include_pipeline_skeleton_block=False` (the default) must produce byte-identical output to
    the pre-Phase-3 signature on every combination of the other flag."""
    assert build_system_prompt(False, include_pipeline_skeleton_block=False) == SYSTEM_PROMPT
    assert build_system_prompt() == SYSTEM_PROMPT
    assert build_system_prompt(True, include_pipeline_skeleton_block=False) == (
        SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK
    )


def test_build_system_prompt_pipeline_skeleton_true_appends_block():
    full = build_system_prompt(False, include_pipeline_skeleton_block=True)
    assert full == SYSTEM_PROMPT + "\n" + PIPELINE_SKELETON_BLOCK
    both = build_system_prompt(True, include_pipeline_skeleton_block=True)
    assert both == SYSTEM_PROMPT + "\n" + DOMAIN_SCIENCE_BLOCK + "\n" + PIPELINE_SKELETON_BLOCK


def test_repair_messages_require_approach_tag_in_format():
    """Phase 3: every repair-retry reply format spec must now ask for <approach> too, or a
    repair-retry reply would be told to OMIT the tag it's otherwise expected to include."""
    assert "<approach>" in _REPAIR_SUFFIX
    assert "<approach>" in build_validation_repair_message(["some violation"])


def test_build_program_block_stage_hints_appends_likely_stage_suffix():
    from meridia.evolution.fitness import ConcreteMiss

    misses = [
        ConcreteMiss(
            tic_id="1234567",
            seed=3,
            case="weak",
            kind="no_candidate",
            nominal_depth_ppm=310.0,
            true_period_days=7.42,
            recovered_period_days=None,
            period_ratio=None,
            top_score=None,
            tau=12.3,
            status=None,
        ),
        ConcreteMiss(
            tic_id="5678901",
            seed=1,
            case="moderate",
            kind="crashed",
            nominal_depth_ppm=700.0,
            true_period_days=3.0,
            recovered_period_days=None,
            period_ratio=None,
            top_score=None,
            tau=12.3,
            status=None,
        ),
    ]
    block_off = build_program_block(
        "PARENT", "DETECTOR = None", "an idea", 0.3, None, None, concrete_misses=misses
    )
    assert "[likely stage:" not in block_off

    block_on = build_program_block(
        "PARENT",
        "DETECTOR = None",
        "an idea",
        0.3,
        None,
        None,
        concrete_misses=misses,
        stage_hints=True,
    )
    assert "[likely stage: detrend/search]" in block_on
    # "crashed" has no reliable stage attribution -- no hint suffix for that line.
    assert "CRASHED" in block_on
    crashed_line = next(line for line in block_on.splitlines() if "CRASHED" in line)
    assert "[likely stage:" not in crashed_line


def test_domain_science_block_has_load_bearing_anchors():
    """Positive control for the tripwire test: proves a future rewording that guts the content
    is also caught. Restricted to phrases confirmed against the source paper
    (docs/phase1_plan_review.md item A.3) -- NOT the exact 0.88 ratio or `dof = N - 1` (the
    correct dof is N, and that veto isn't literature-sourced precisely enough to freeze)."""
    assert "single-event" in DOMAIN_SCIENCE_BLOCK
    assert "p < 0.01" in DOMAIN_SCIENCE_BLOCK
    assert "Robnik" in DOMAIN_SCIENCE_BLOCK
    assert "N = 1" in DOMAIN_SCIENCE_BLOCK
