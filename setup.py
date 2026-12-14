"""Select the runtime modules from the source checkout's tools directory."""

import os
import platform
import sys
import sysconfig

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def find_package_modules(self, package, package_dir):
        return [
            entry for entry in super().find_package_modules(package, package_dir)
            if entry[1] in ("__init__", "rust_jsonl") or entry[1].startswith("qiskit_rust_")
        ]



# A universal Python interpreter can build a native, single-architecture
# Rust binary. Keep the wheel tag aligned with the binary being built.
if sys.platform == "darwin":
    arch_flags = os.environ.setdefault("ARCHFLAGS", f"-arch {platform.machine()}").split()
    host_platform = sysconfig.get_platform()
    if host_platform.endswith("-universal2") and len(arch_flags) == 2 and arch_flags[0] == "-arch":
        os.environ.setdefault(
            "_PYTHON_HOST_PLATFORM",
            host_platform.removesuffix("universal2") + arch_flags[1],
        )

setup(cmdclass={"build_py": BuildPy})
