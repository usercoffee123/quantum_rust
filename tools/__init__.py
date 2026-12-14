"""Python entry points for the Rust simulator."""

__all__ = ["RustBackend"]


def __getattr__(name):
    if name == "RustBackend":
        from .qiskit_rust_backend import RustBackend

        return RustBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
