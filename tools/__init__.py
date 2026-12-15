"""Python entry points for the Rust simulator."""

__all__ = ["RustBackend", "RustEstimatorV2"]


def __getattr__(name):
    if name == "RustBackend":
        from .qiskit_rust_backend import RustBackend

        return RustBackend
    if name == "RustEstimatorV2":
        from .qiskit_rust_primitives import RustEstimatorV2

        return RustEstimatorV2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
