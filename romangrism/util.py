"""Small shared helpers."""
import contextlib
import json
import warnings

import numpy as np

# numpy warns (RuntimeWarning, via warnings.warn, not np.errstate) when a
# nan-aware reduction meets a slice with no finite values. The result is
# NaN, which is what the callers below want: "no data here".
_EMPTY_SLICE = ("Mean of empty slice|All-NaN slice encountered|"
                "Degrees of freedom <= 0")


@contextlib.contextmanager
def nan_ok():
    """Silence only the expected 'no finite data' warnings (empty or
    all-NaN slices, 0/0 and x/0 -> NaN/inf). Any other warning still shows.
    Use only around code whose callers handle NaN results."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_EMPTY_SLICE,
                                category=RuntimeWarning)
        with np.errstate(invalid="ignore", divide="ignore"):
            yield


def load_json(path):
    """json.load with the file closed afterwards."""
    with open(path) as f:
        return json.load(f)
