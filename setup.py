from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "kvserve._C",
        sources=[
            "cpp/src/block_manager.cpp",
            "cpp/src/quant.cpp",
            "cpp/src/bindings.cpp",
        ],
        include_dirs=["cpp/include"],
        cxx_std=17,
        extra_compile_args=["-O3", "-fopenmp", "-mavx2", "-mfma", "-Wall", "-Wextra"],
        extra_link_args=["-fopenmp"],
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
