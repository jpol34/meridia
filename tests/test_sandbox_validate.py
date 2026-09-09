from __future__ import annotations

from meridia.sandbox.validate import validate_candidate_source

_VALID_SOURCE = """
import numpy as np
from astropy.timeseries import BoxLeastSquares
from meridia.detectors.base import Candidate, DetectionResult

class MyDetector:
    name = "my_detector"
    version = "0.1.0"

    def detect(self, time, flux, flux_err=None):
        model = BoxLeastSquares(time, flux, dy=flux_err)
        period_grid = np.linspace(0.5, 15.0, 100)
        result = model.power(period_grid, [0.1])
        idx = int(np.argmax(result.power))
        candidate = Candidate(
            period_days=float(result.period[idx]),
            epoch_btjd=float(result.transit_time[idx]),
            duration_days=float(result.duration[idx]),
            depth_ppm=float(result.depth[idx] * 1e6),
            score=float(result.power[idx]),
            rank=1,
        )
        return DetectionResult(
            detector_name=self.name, detector_version=self.version,
            candidates=[candidate], runtime_seconds=0.1, metadata={},
        )

DETECTOR = MyDetector()
"""


def test_valid_candidate_passes():
    assert validate_candidate_source(_VALID_SOURCE) == []


def test_sklearn_collections_functools_imports_allowed():
    """Regression test: sklearn/collections/functools were missing from the original allowlist
    for no security reason -- the spec explicitly lists scikit-learn as a dependency and asks
    for candidates to explore structurally different approaches ('ensemble strategies'), which
    was impossible without this."""
    for source in (
        "from sklearn.gaussian_process import GaussianProcessRegressor\nDETECTOR = None\n",
        "import collections\nDETECTOR = None\n",
        "from functools import lru_cache\nDETECTOR = None\n",
    ):
        assert validate_candidate_source(source) == []


def test_time_import_allowed():
    """Regression test: a live evolve run found every LLM-generated candidate independently
    importing `time` (to compute runtime_seconds, as the contract requires and the baseline
    detector itself does) and getting rejected, because `time` was missing from
    ALLOWED_IMPORT_ROOTS -- wasting the whole run's LLM budget on stage0 rejections."""
    violations = validate_candidate_source("import time\nDETECTOR = None\n")
    assert violations == []


def test_rejects_import_os():
    violations = validate_candidate_source("import os\nDETECTOR = None\n")
    assert any("os" in v for v in violations)


def test_rejects_eval_call():
    violations = validate_candidate_source("eval('1+1')\nDETECTOR = None\n")
    assert any("eval" in v for v in violations)


def test_rejects_open_call():
    violations = validate_candidate_source("open('/etc/passwd')\nDETECTOR = None\n")
    assert any("open" in v for v in violations)


def test_rejects_dunder_import_call():
    violations = validate_candidate_source("__import__('os')\nDETECTOR = None\n")
    assert any("__import__" in v for v in violations)


def test_rejects_subprocess_import():
    violations = validate_candidate_source("import subprocess\nDETECTOR = None\n")
    assert any("subprocess" in v for v in violations)


def test_rejects_dunder_attribute_access():
    violations = validate_candidate_source("x = (1).__class__.__mro__\nDETECTOR = None\n")
    assert any("__mro__" in v for v in violations)


def test_bare_class_attribute_is_allowed():
    """Regression test: a live evolve run found candidate code doing a benign
    `self.__class__.__name__`-style access getting rejected outright. Bare `.__class__` is
    harmless -- reaching anything dangerous still requires chaining to a still-forbidden dunder
    (`.__mro__`, `.__subclasses__`, `.__globals__`, ...), each caught independently."""
    violations = validate_candidate_source(
        "name = type(self).__class__.__name__\nDETECTOR = None\n"
    )
    assert violations == []


def test_rejects_syntax_error():
    violations = validate_candidate_source("def broken(:\n")
    assert violations and "syntax error" in violations[0]


def test_future_annotations_import_allowed():
    """Regression test: `from __future__ import annotations` was rejected before this change
    (`__future__` doesn't start with `_` but also wasn't in the original small enumerated
    allowlist) -- an entirely ordinary, harmless idiom."""
    violations = validate_candidate_source("from __future__ import annotations\nDETECTOR = None\n")
    assert violations == []


def test_widened_stdlib_allowlist_accepts_safe_modules():
    for module in (
        "random",
        "heapq",
        "bisect",
        "statistics",
        "re",
        "json",
        "copy",
        "enum",
        "abc",
        "operator",
        "warnings",
    ):
        violations = validate_candidate_source(f"import {module}\nDETECTOR = None\n")
        assert violations == [], f"{module} should be allowed, got {violations}"


def test_widened_stdlib_denylist_rejects_dangerous_modules():
    for module in (
        "_socket",
        "posix",
        "nt",
        "_winapi",
        "_posixsubprocess",
        "asyncio",
        "ctypes",
        "signal",
        "gc",
        "inspect",
        "timeit",
        "doctest",
        "pdb",
        "code",
        "os",
        "sys",
        "bz2",
        "antigravity",
        "netrc",
    ):
        violations = validate_candidate_source(f"import {module}\nDETECTOR = None\n")
        assert violations, f"{module} should be rejected"


def test_scipy_submodules_are_allowed():
    """Regression test: scipy's whole namespace (including submodules like scipy.optimize) is
    already in THIRD_PARTY_ALLOWED, and _pre_import_candidate_modules (sandbox/worker.py) already
    pre-imports whatever dotted path a candidate references generically -- so a dotted submodule
    import needs no special-casing in the allowlist itself. Pins Phase 3.3's confirmation of this."""
    for source in (
        "import scipy.optimize\nDETECTOR = None\n",
        "from scipy.optimize import minimize\nDETECTOR = None\n",
    ):
        assert validate_candidate_source(source) == []


def test_pywt_is_allowed():
    """Phase 3.3: pywt (PyWavelets) added to THIRD_PARTY_ALLOWED as the natural detrending/
    whitening axis the allowlist previously blocked outright -- same pure-compute risk profile as
    scipy/sklearn."""
    for source in (
        "import pywt\nDETECTOR = None\n",
        "from pywt import wavedec\nDETECTOR = None\n",
    ):
        assert validate_candidate_source(source) == []


def test_numba_is_still_rejected():
    """Phase 3.3: numba was considered and deliberately deferred, not added -- see the comment
    block above THIRD_PARTY_ALLOWED in sandbox/validate.py for the reasoning (determinism: numba's
    nopython-mode np.random keeps separate per-thread state unreachable from the sandbox's
    per-item RNG seeding; parallel=True/prange nondeterminism; repeated per-item JIT compile cost
    against a tight per-item timeout). This test pins that a future change to allow it is
    deliberate, not accidental."""
    violations = validate_candidate_source("import numba\nDETECTOR = None\n")
    assert any("numba" in v for v in violations)


def test_bare_name_reference_check_stays_scoped_to_small_set():
    """The bare-Name-reference check must only fire for the small, explicit
    FORBIDDEN_NAME_REFERENCES set, NOT the ~100-name STDLIB_DENYLIST -- otherwise a candidate with
    an entirely ordinary local variable/parameter named `signal`, `select`, or `code` (all
    plausible in a transit-detection codebase) would be incorrectly rejected even though it never
    imports any of those modules."""
    for varname in ("signal", "select", "code", "resource", "types", "queue"):
        violations = validate_candidate_source(f"{varname} = 1\nDETECTOR = None\n")
        assert violations == [], (
            f"bare reference to {varname!r} should be allowed, got {violations}"
        )
