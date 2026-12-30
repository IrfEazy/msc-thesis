from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    """The package directory is this directory: keep setup.py out of the package."""

    def find_package_modules(self, package, package_dir):
        return [m for m in super().find_package_modules(package, package_dir) if m[1] != "setup"]


setup(
    name="MLC",
    version="0.1",
    packages=["MLC"],
    package_dir={"MLC": "."},
    cmdclass={"build_py": BuildPy},
    install_requires=["numpy", "scikit-learn", "scipy"],
)
