"""Share simulator defaults and normalize Rust and Aer option names."""

from collections.abc import Mapping
from math import isfinite
import os
from operator import index
from secrets import randbits
import sys
from typing import NamedTuple


DEFAULT_SHOTS = 1024
PRECISIONS = ("f64", "f32", "f16")
LEGACY_BLAS_BACKENDS = ("auto", "native")
KERNEL_BACKENDS = ("native", "qblas_scalar", "qblas_simd")

_EXECUTOR_OPTIONS = {
    "parallel_threshold", "max_loop_iterations", "memory_limit_bytes", "workspace_limit_bytes",
    "result_limit_bytes", "optimize", "fusion", "blas_backend", "kernel_backend", "trajectory_checkpoint",
    "trajectory_parallelism", "terminal_pauli_sampling", "shot_branching",
}
_DEFAULT_STATE_MEMORY = 256 << 20
_AMPLITUDE_BYTES = {"f16": 4, "f32": 8, "f64": 16}


def statevector_bytes(qubits, precision):
    return _AMPLITUDE_BYTES[precision] << qubits


def normalize_backend_options(options, overrides=None):
    """Combine a backend_options mapping with direct executor options."""
    if options is not None and not isinstance(options, Mapping):
        raise TypeError("backend_options must be a mapping or None")
    overrides = overrides or {}
    if options is None and not overrides:
        return None
    nested = {} if options is None else dict(options)
    unknown = nested.keys() - _EXECUTOR_OPTIONS
    if unknown:
        raise ValueError(f"unknown Rust backend options: {', '.join(sorted(map(str, unknown)))}")
    unknown = overrides.keys() - _EXECUTOR_OPTIONS
    if unknown:
        raise TypeError(f"unknown Rust executor options: {', '.join(sorted(unknown))}")
    for name, value in overrides.items():
        _option(nested, name, value)
    if nested.get("blas_backend", "auto") not in LEGACY_BLAS_BACKENDS:
        raise ValueError("blas_backend accepts only the legacy values 'auto' and 'native'")
    if nested.get("kernel_backend", "native") not in KERNEL_BACKENDS:
        raise ValueError(f"kernel_backend must be one of {', '.join(KERNEL_BACKENDS)}")
    return nested


def _nonnegative(name, value):
    if isinstance(value, bool) or (number := index(value)) < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return number


def normalize_options(source):
    options = dict(source)
    validate_method(options.get("method", "statevector"))
    if "device" in options:
        device = options["device"]
        if device not in ("CPU", "Metal"):
            raise ValueError("RustBackend supports device='CPU' or device='Metal'")
        if device == "Metal" and sys.platform != "darwin":
            raise ValueError("Metal execution requires macOS")
    if options.pop("meas_level", 2) != 2:
        raise ValueError("RustBackend supports meas_level=2 for classified measurements")
    if "precision" in options:
        options["precision"] = {"single": "f32", "double": "f64"}.get(
            options["precision"], options["precision"]
        )
    if "max_parallel_threads" in options:
        threads = _nonnegative("max_parallel_threads", options.pop("max_parallel_threads"))
        _option(options, "threads", threads or os.cpu_count() or 1)

    executor = {name: options.pop(name) for name in sorted(_EXECUTOR_OPTIONS & options.keys())}
    aliases = {
        "fusion_enable": "fusion",
        "shot_branching_enable": "shot_branching",
        "max_memory_mb": "memory_limit_bytes",
        "statevector_parallel_threshold": "parallel_threshold",
    }
    for name in aliases.keys() & options.keys():
        value = options.pop(name)
        if name in ("fusion_enable", "shot_branching_enable"):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a Boolean")
        else:
            value = _nonnegative(name, value)
            if name == "max_memory_mb":
                value = (value << 20) or _DEFAULT_STATE_MEMORY
            else:
                value = min(1 << min(value + 1, sys.maxsize.bit_length()), sys.maxsize)
        _option(executor, aliases[name], value)
    if executor or "backend_options" in options:
        options["backend_options"] = normalize_backend_options(options.get("backend_options"), executor)
    return options


class RunSettings(NamedTuple):
    """Job options that are consumed by the backend, plus the options sent to Rust."""

    program: dict
    device: str
    zero_threshold: float
    runtime_parameter_bind: bool
    seed: int


def run_settings(defaults, run_options):
    """Validate a private copy of backend defaults and separate job-level options."""
    run_options = normalize_options(run_options)
    unknown = run_options.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unsupported Rust backend options: {', '.join(sorted(unknown))}")
    if run_options.get("backend_options") is not None:
        run_options["backend_options"] = {
            **(defaults["backend_options"] or {}), **run_options["backend_options"],
        }
    options = {**defaults, **run_options}
    device = options.pop("device")
    zero_threshold = float(options.pop("zero_threshold"))
    if not isfinite(zero_threshold) or zero_threshold < 0:
        raise ValueError("zero_threshold must be finite and nonnegative")
    runtime_parameter_bind = options.pop("runtime_parameter_bind_enable")
    if not isinstance(runtime_parameter_bind, bool):
        raise ValueError("runtime_parameter_bind_enable must be a Boolean")
    for name in ("shots", "threads"):
        if isinstance(options[name], bool) or index(options[name]) < 1:
            raise ValueError(f"{name} must be a positive integer")
        options[name] = index(options[name])
    if not isinstance(options["memory"], bool):
        raise ValueError("memory must be a Boolean")
    configured_seed = options.pop("seed_simulator")
    try:
        seed = randbits(64) if configured_seed is None else index(configured_seed)
    except TypeError as exc:
        raise ValueError("seed_simulator must be an unsigned 64-bit integer") from exc
    if not 0 <= seed < 1 << 64:
        raise ValueError("seed_simulator must be an unsigned 64-bit integer")

    return RunSettings(options, device, zero_threshold, runtime_parameter_bind, seed)


def _memory_budget(backend_options):
    value = (backend_options or {}).get("memory_limit_bytes", _DEFAULT_STATE_MEMORY)
    return min(_nonnegative("memory_limit_bytes", value), sys.maxsize)


def statevector_capacity(precision, backend_options):
    """Return the number of fully active qubits that fit in a single state."""
    if precision not in _AMPLITUDE_BYTES:
        raise ValueError("precision must be f16, f32, or f64")
    amplitudes = _memory_budget(backend_options) // _AMPLITUDE_BYTES[precision]
    return max(0, amplitudes.bit_length() - 1)


def validate_method(method):
    if method != "statevector":
        raise ValueError(f"unsupported Rust simulation method {method!r}. Use 'statevector'.")


def _option(options, key, value):
    if key in options and options[key] != value:
        raise ValueError(f"conflicting values for {key}")
    options[key] = value
