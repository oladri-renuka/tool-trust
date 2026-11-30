"""BFCL executable-result comparison, applied to already-computed values.

Origin: ``executable_checker_simple`` and ``patten_matcher`` in BFCL
``bfcl/eval_checker/executable_eval/executable_checker.py`` (gorilla @ 4d05b53). Licensed under
Apache-2.0; see NOTICE.

Change: the original ``exec``s a call string and then compares. Here execution happens elsewhere
(``tooltrust.execution``, sandboxed, per provider) and only the comparison is kept, so the same rule
judges every provider. ``REAL_TIME_MATCH_ALLOWED_DIFFERENCE`` is 0.2 in ``bfcl/constants/eval_config.py``
at that commit (the inline comment there says 5%; the constant is what runs). All 93 instances used
in this project are ``exact_match``.
"""
from __future__ import annotations

REAL_TIME_MATCH_ALLOWED_DIFFERENCE = 0.2


def _pattern_match(out, expected) -> bool:
    if type(out) != type(expected):
        return False
    if isinstance(out, dict):
        return set(out) == set(expected)
    if isinstance(out, list):
        return len(out) == len(expected)
    return True


def results_match(out, expected, result_type: str) -> bool:
    if isinstance(out, tuple):
        out = list(out)
    if result_type == "exact_match":
        return out == expected
    if result_type == "real_time_match":
        num = (int, float)
        if type(expected) in num and type(out) in num:
            lo = expected * (1 - REAL_TIME_MATCH_ALLOWED_DIFFERENCE)
            hi = expected * (1 + REAL_TIME_MATCH_ALLOWED_DIFFERENCE)
            return lo <= out <= hi
        return False
    return _pattern_match(out, expected)
