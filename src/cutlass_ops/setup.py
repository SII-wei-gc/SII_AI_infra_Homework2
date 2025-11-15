import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

CUTLASS_PATH = os.environ.get('CUTLASS_PATH', '/pfs/wgc/somecode/learncuda/cutlass')

setup(
    name="cutlass_conv",
    ext_modules=[
        CUDAExtension(
            name="cutlass_conv",
            sources=[
                "binding.cpp",
                "cutlass_conv_fprop.cu",
                "cutlass_conv_wgrad.cu",
                "cutlass_conv_dgrad.cu"
            ],
            include_dirs=[
                os.path.join(CUTLASS_PATH, 'include'),
                os.path.join(CUTLASS_PATH, 'tools', 'util', 'include'),
            ],
            extra_compile_args={
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                ],
                "cxx": ["-O3", "-std=c++17"]
            }
        )
    ],
    cmdclass={"build_ext": BuildExtension}
)
