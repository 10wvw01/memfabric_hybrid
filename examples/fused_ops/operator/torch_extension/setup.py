import glob
import os

import torch_npu
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import NpuExtension

PYTORCH_NPU_INSTALL_PATH = os.path.dirname(os.path.abspath(torch_npu.__file__))
BASE_DIR = os.path.dirname(os.path.realpath(__file__))

# 收集 csrc 下全部 cpp：ops_common.cpp（公共机制）/ ops_def_registration.cpp
# （算子签名注册）/ npu_memfabric_matmul_all_reduce.cpp（算子宿主入口）。
source_files = glob.glob(os.path.join(BASE_DIR, "memfabric_fused_ops/csrc", "*.cpp"))

# 扩展只做注册与透传：编译期只需要 ACL 头文件路径，aclnn 符号全部在
# 运行时经 dlopen/dlsym 解析，因此不写 libraries=。
ext = NpuExtension(
    name="memfabric_fused_ops.native_ops",
    sources=source_files,
    include_dirs=[os.path.join(BASE_DIR, "..", "op_kernel")],
    extra_compile_args=[
        '-I' + os.path.join(PYTORCH_NPU_INSTALL_PATH, "include/third_party/acl/inc"),
    ],
)

setup(
    name="memfabric_fused_ops",
    version='1.0',
    ext_modules=[ext],
    packages=find_packages(),
    cmdclass={"build_ext": BuildExtension},
)
