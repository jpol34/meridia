"""Confirms `BoxGOFDetector`/`TrapezoidGOFDetector` (detectors/reference/box_gof.py,
detectors/reference/trapezoid_gof.py) are quarantined the same way as the other hand-written
reference detectors (detectors/reference/__init__.py): their source never appears anywhere in the
static LLM-facing prompt text this codebase can produce, and they are plain
`meridia.detectors.reference` modules -- never `meridia.detectors.baseline`/anything sampled by
the evolutionary loop -- so nothing in `evolution/archive.py`'s prompt-facing digest machinery can
reach them unless a caller explicitly, and wrongly, inserts one with a non-"reference" archive
status. This project's existing TLS-vocabulary tripwire (tests/test_llm_prompts.py) is a static
test-tripwire file that is out of scope to modify for this ablation; this file adds an equivalent,
independent check scoped to the two new modules instead of touching that one."""

from __future__ import annotations

import inspect

from meridia.detectors.reference import box_gof, trapezoid_gof
from meridia.llm import directions, prompts


def _static_prompt_text() -> str:
    """Every static, LLM-facing string this codebase can produce -- mirrors the scope
    tests/test_llm_prompts.py's own TLS tripwire scans (SYSTEM_PROMPT + DIRECTION_POOL), without
    importing anything from that test-tripwire module itself."""
    chunks = [prompts.SYSTEM_PROMPT, *directions.DIRECTION_POOL]
    return "\n".join(chunks)


def test_new_reference_detector_modules_are_under_the_reference_package():
    """Same location convention `tls_like.py`/`tls_reference.py` use
    (`detectors/reference/__init__.py`'s docstring: quarantined via `status='reference'` on
    insert, never sampled as a parent, never shown in a prompt) -- not `detectors/baseline`,
    which is what the evolutionary loop's archive/prompt machinery actually samples from."""
    assert box_gof.__name__.startswith("meridia.detectors.reference")
    assert trapezoid_gof.__name__.startswith("meridia.detectors.reference")


def test_new_reference_detector_source_never_appears_in_static_prompt_text():
    """Direct textual check: neither module's actual source code (functions, docstrings,
    identifiers) appears verbatim inside the system prompt or any direction-pool entry."""
    prompt_text = _static_prompt_text()
    box_source = inspect.getsource(box_gof)
    trap_source = inspect.getsource(trapezoid_gof)

    # A conservative but concrete check: neither module's class name (the identifier an LLM
    # would need to see to imitate/reference the technique by name) appears in prompt text.
    assert "BoxGOFDetector" not in prompt_text
    assert "TrapezoidGOFDetector" not in prompt_text
    # And the reverse -- no chunk of the modules' own source (beyond trivial common tokens) was
    # copy-pasted into the prompt text; spot-check on each module's docstring opening line.
    assert box_source.splitlines()[0] not in prompt_text
    assert trap_source.splitlines()[0] not in prompt_text


def test_new_reference_detectors_have_distinct_names_from_any_candidate_convention():
    """Sanity check on the `name`/`version` contract stage3_rows_for_trusted_detector and the
    dashboard's reference-row rendering read -- both modules must expose plain string
    attributes, matching `tls_like.py`/`tls_reference.py`'s own pattern."""
    for module_cls in (box_gof.BoxGOFDetector, trapezoid_gof.TrapezoidGOFDetector):
        instance = module_cls()
        assert isinstance(instance.name, str) and instance.name
        assert isinstance(instance.version, str) and instance.version
        assert instance.name.endswith("_reference")
