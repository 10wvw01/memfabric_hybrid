import warnings

import torch
import torch_npu

# 先加载扩展注册算子，再由 session 读取扩展导出的形状约束。
from . import native_ops
from .session import (
    DEFAULT_POOL_BYTES,
    KERNEL_MAX_ROWS,
    KERNEL_MIN_ROWS,
    KERNEL_ROWS_ALIGN,
    KERNEL_WIDTH,
    POOL_FLOOR_BYTES,
    SmemSession,
)

__all__ = [
    "DEFAULT_POOL_BYTES",
    "KERNEL_MAX_ROWS",
    "KERNEL_MIN_ROWS",
    "KERNEL_ROWS_ALIGN",
    "KERNEL_WIDTH",
    "POOL_FLOOR_BYTES",
    "SmemSession",
    "native_ops",
]

# 把 torch.ops.custom.npu_memfabric_matmul_all_reduce 镜像到 torch_npu 命名空间，
# 使 torch_npu.npu_memfabric_matmul_all_reduce(...) 与 torch.ops.custom 调用等价可用。
# 注意：torch.ops.custom 是 OpNamespaceProxy，dir() 不会列出已注册算子名，
# 因此这里用静态名单逐个挂载。
_CUSTOM_OP_NAMES = ("npu_memfabric_matmul_all_reduce",)
custom_ops_module = getattr(torch.ops, 'custom', None)
if custom_ops_module is None:
    warnings.warn(
        "torch.ops.custom not found, mount custom ops to torch_npu failed. "
        "Please use torch.ops.custom.xxx instead of torch_npu.xxx."
    )
else:
    for op_name in _CUSTOM_OP_NAMES:
        setattr(torch_npu, op_name, getattr(custom_ops_module, op_name))
