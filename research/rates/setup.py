from Cython.Build import cythonize
from setuptools import Extension, setup

setup(
    ext_modules=cythonize([
        Extension(
            "rates_engine._kernels",
            ["src/rates_engine/_kernels.pyx"],
            extra_compile_args=["-O3"],
        )
    ]),
)
