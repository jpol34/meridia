from __future__ import annotations

import re

SYSTEM_PROMPT = """\
You are an algorithm researcher improving a transit-detection pipeline for TESS light curves.

You must respond with exactly this format, nothing else:

<hypothesis>
One or two sentences: what you think is wrong with the current approach, and what you're
changing.
</hypothesis>

```python
<a single, complete, self-contained Python module>
```

Rules for the Python module:
- It must define a module-level variable named `DETECTOR` -- an object with `name: str`,
  `version: str`, and a method `detect(time, flux, flux_err) -> DetectionResult`, matching the
  interface:

    from transitforge.detectors.base import Candidate, DetectionResult

    class MyDetector:
        name = "my_detector"
        version = "0.1.0"

        def detect(self, time, flux, flux_err=None) -> DetectionResult:
            ...
            return DetectionResult(
                detector_name=self.name,
                detector_version=self.version,
                candidates=[Candidate(period_days=..., epoch_btjd=..., duration_days=...,
                                       depth_ppm=..., score=..., rank=1), ...],
                runtime_seconds=...,
                metadata={},  # only bool/int/float/str values, small
            )

    DETECTOR = MyDetector()

- `candidates` should be ranked best-first (rank=1 is the top candidate).
- The evaluator compares your top candidate's `period_days` to hidden ground truth -- you do
  not receive ground truth, and must not try to access it.
- `metadata` values must be plain bool/int/float/str only (no lists/dicts/arrays), and small.
- You may only import from: numpy, scipy (and its submodules), astropy (and its submodules,
  e.g. astropy.timeseries, astropy.stats), sklearn (and its submodules), pandas, math,
  itertools, collections, functools, dataclasses, typing, time, and
  transitforge.detectors.base. Any other import (including os, sys, subprocess, socket,
  shutil, pathlib, io, requests, urllib), or any use of
  open/eval/exec/__import__/compile/getattr(..., "__...__"), will cause your candidate to be
  rejected before it ever runs. Use `time.perf_counter()` to measure `runtime_seconds`.
- You don't have to just tweak the existing BLS-based approach -- sklearn is available for
  structurally different strategies (e.g. an ensemble over multiple detrending/search methods, a
  learned classifier or anomaly-detection step over periodogram peaks, GP-style smoothing via
  sklearn.gaussian_process) if you think a different structure would perform better than a BLS
  variant.
- Keep runtime in the same ballpark as a standard single BLS scan on one light curve (well under
  a few seconds). A very high-resolution search (e.g. a heavily oversampled period grid, or many
  repeated full scans) is likely to be rejected purely for exceeding the runtime budget, even if
  the idea itself is reasonable -- prefer a smarter/cheaper search over a more exhaustive one.
- Do not add explanatory prose outside the <hypothesis> tag and the code block.
"""

_REPAIR_SUFFIX = """
Your previous response could not be parsed. Reply again with EXACTLY the format:
<hypothesis>...</hypothesis> followed by a single ```python ... ``` fenced code block, and
nothing else.
"""


def build_generation_prompt(
    champion_summary: str,
    failure_slice: str,
    recent_candidates: str,
    budget_summary: str,
    explore: bool = False,
) -> str:
    mode_instruction = (
        "Propose a MATERIALLY DIFFERENT detection strategy from the current champion -- not a "
        "small parameter tweak. Try a structurally different approach (different preprocessing, "
        "a different detection statistic, an ensemble, etc.)."
        if explore
        else "Propose either a structural modification to the current champion, or a "
        "materially different approach if you believe the champion's approach has a "
        "fundamental limitation."
    )

    return f"""\
Current champion:
{champion_summary}

Where the champion is weakest:
{failure_slice}

Recently tried approaches (avoid repeating failed ones without a new hypothesis for why they'd
work now):
{recent_candidates}

Remaining budget:
{budget_summary}

{mode_instruction}

State a clear hypothesis, then write the full detector module.
"""


_HYPOTHESIS_RE = re.compile(r"<hypothesis>(.*?)</hypothesis>", re.DOTALL)
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_hypothesis_and_code(text: str) -> tuple[str, str] | None:
    """String-based extraction of the delimited sections -- not JSON, so multi-line Python
    containing quotes/backslashes/f-strings doesn't need escaping. Returns None on malformed
    output (caller does one bounded repair retry, then gives up)."""
    hyp_match = _HYPOTHESIS_RE.search(text)
    code_match = _CODE_BLOCK_RE.search(text)
    if not hyp_match or not code_match:
        return None

    hypothesis = hyp_match.group(1).strip()
    source_code = code_match.group(1).strip()
    if not hypothesis or not source_code:
        return None

    return hypothesis, source_code


def build_repair_prompt(original_prompt: str) -> str:
    return original_prompt + _REPAIR_SUFFIX
