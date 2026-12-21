"""Anti-fabrication helpers: check that numbers in AI-written text appear in the data it was given."""

import re
from collections.abc import Iterable

_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?\s*(%|[kKmMbB]\b)?")
_YEAR = re.compile(r"^(19|20)\d{2}$")
_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9}


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def numbers_in(text: str) -> list[tuple[str, float, int, bool]]:
    """(raw, value, decimals, is_percent) for each number in ``text``."""
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group(0).strip()
        core = re.sub(r"[%kKmMbB\s]+$", "", raw).replace(",", "")
        try:
            value = float(core)
        except ValueError:
            continue
        suffix = m.group(1)
        pct = suffix == "%"
        if suffix and not pct:
            value *= _SUFFIX[suffix.lower()]
        out.append((raw, value, _decimals(core), pct))
    return out


def flatten_numbers(values: Iterable) -> list[float]:
    out: list[float] = []
    for v in values:
        if isinstance(v, bool):
            continue
        if isinstance(v, int | float):
            out.append(float(v))
        elif isinstance(v, dict):
            out += flatten_numbers(v.values())
        elif isinstance(v, list | tuple):
            out += flatten_numbers(v)
        elif isinstance(v, str):
            out += [n[1] for n in numbers_in(v)]
    return out


def unverified_numbers(text: str, source_values: Iterable, allow_small_ints: bool = True) -> list[str]:
    """Numbers in ``text`` that cannot be matched (allowing rounding, %, k/M/B) to ``source_values``."""
    pool = flatten_numbers(source_values)
    pool += [v * 100 for v in pool if abs(v) <= 1.5]  # fractions quoted as percentages
    bad = []
    for raw, value, dec, pct in numbers_in(text):
        if _YEAR.match(raw.replace(",", "")) or (allow_small_ints and dec == 0 and abs(value) <= 12 and not pct):
            continue
        tol = 0.5 * 10 ** (-dec) * (1 + 1e-9)
        if pct:
            tol = max(tol, 0.5)
        elif raw[-1:].lower() in _SUFFIX:  # abbreviated (1.2k): rounding error scales with the unit
            tol = 0.5 * 10 ** (-dec) * _SUFFIX[raw[-1].lower()]
        if not any(abs(value - p) <= tol or abs(value - p) <= abs(p) * 0.0051 for p in pool):
            bad.append(raw)
    return bad
