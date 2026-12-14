"""Translate common Aer option names to existing Rust executor options."""

from math import isqrt
import os
from operator import index
import sys


def normalize_options(source):
    options = dict(source)
    device = options.pop("device", "CPU")
    if device != "CPU":
        raise ValueError("RustBackend supports device='CPU'")
    if "precision" in options:
        options["precision"] = {"single": "f32", "double": "f64"}.get(
            options["precision"], options["precision"]
        )
    if "max_parallel_threads" in options:
        value = options.pop("max_parallel_threads")
        if isinstance(value, bool) or index(value) < 0:
            raise ValueError("max_parallel_threads must be a nonnegative integer")
        _option(options, "threads", index(value) or os.cpu_count() or 1)

    aliases = {
        "fusion_enable": "fusion",
        "shot_branching_enable": "shot_branching",
        "max_memory_mb": "memory_limit_bytes",
        "statevector_parallel_threshold": "parallel_threshold",
        "matrix_product_state_max_bond_dimension": "matrix_product_state_max_bond_dimension",
        "matrix_product_state_truncation_threshold": "matrix_product_state_truncation_threshold",
    }
    if aliases.keys() & options.keys():
        nested = dict(options.get("backend_options") or {})
        for name in aliases.keys() & options.keys():
            value = options.pop(name)
            if name in ("fusion_enable", "shot_branching_enable"):
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be a Boolean")
            elif name == "max_memory_mb":
                if isinstance(value, bool) or index(value) < 0:
                    raise ValueError("max_memory_mb must be a nonnegative integer")
                if value == 0:
                    continue
                value = index(value) << 20
            elif name == "statevector_parallel_threshold":
                if isinstance(value, bool) or index(value) < 0:
                    raise ValueError("statevector_parallel_threshold must be a nonnegative integer")
                value = min(1 << min(index(value) + 1, sys.maxsize.bit_length()), sys.maxsize)
            _option(nested, aliases[name], value)
        options["backend_options"] = nested
    return options


_DEFAULT_STATE_MEMORY = 256 << 20
_AMPLITUDE_BYTES = {"f16": 4, "f32": 8, "f64": 16}


def _memory_budget(backend_options):
    value = (backend_options or {}).get("memory_limit_bytes", _DEFAULT_STATE_MEMORY)
    if isinstance(value, bool) or index(value) < 0:
        raise ValueError("memory_limit_bytes must be a nonnegative integer")
    return min(index(value), sys.maxsize)


def statevector_capacity(precision, backend_options):
    """Return the number of fully active qubits that fit in a single state."""
    if precision not in _AMPLITUDE_BYTES:
        raise ValueError("precision must be f16, f32, or f64")
    amplitudes = _memory_budget(backend_options) // _AMPLITUDE_BYTES[precision]
    return max(0, amplitudes.bit_length() - 1)


def target_width(method, precision, backend_options):
    """Infer the logical target where the simulation method gives a fixed bound."""
    if method == "statevector":
        return statevector_capacity(precision, backend_options)
    if method == "density_matrix":
        elements = _memory_budget(backend_options) // _AMPLITUDE_BYTES["f64"]
        return max(0, (elements.bit_length() - 1) // 2)
    if method == "stabilizer":
        budget = _memory_budget(backend_options)
        lower, upper = 0, isqrt(2 * budget) + 1
        while upper - lower > 1:
            width = (lower + upper) // 2
            # One scratch row and two packed Pauli masks plus a phase per row.
            row_words = 2 * ((width + 63) // 64) + 1
            if (2 * width + 1) * row_words * 8 <= budget:
                lower = width
            else:
                upper = width
        return lower
    if method in ("automatic", "matrix_product_state"):
        # A fixed width would hide circuits whose selected representation fits.
        return None
    raise ValueError(f"unknown Rust simulation method {method!r}")


def _option(options, key, value):
    if key in options and options[key] != value:
        raise ValueError(f"conflicting values for {key}")
    options[key] = value
