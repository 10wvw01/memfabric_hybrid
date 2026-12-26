#include <torch/extension.h>
#include <torch/library.h>

#include "memfabric_matmul_all_reduce_inline_layout.h"

// 两个 rank 交换局部结果，在每个 AICore 内部用 Vector 完成 FP16 加法。
// 保持现有算子签名，y 由调用方预分配。
TORCH_LIBRARY(custom, m) {
    m.def("npu_memfabric_matmul_all_reduce(Tensor x, Tensor w, Tensor! y, int gva, "
          "int symm, int status_ptr, int trace_ptr, int rank, int epoch, "
          "int rows) -> Tensor");
}

// 导出与算子共用的内存布局和启动参数。
namespace custom {
void bindPrefill(pybind11::module_& m);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    custom::bindPrefill(m);
    m.def("pool_floor_bytes", []() { return static_cast<int64_t>(kInlinePoolFloor); },
          "Minimum per-rank symmetric pool bytes required by this operator");
    m.def("wait_log_layout", []() { return pybind11::make_tuple(kWaitLogOff, kWaitLogBytes, kInlineCores); });
    m.def("control_offset", []() { return kCtrlOff; });
    m.def("control_bytes", []() { return kInlineControlBytes; });
    m.def("producer_mask", []() { return kInlineProducerMask; });
    m.def("kernel_width", []() { return static_cast<int64_t>(kWidth); },
          "K == N width of the fixed kernel geometry");
    m.def("kernel_max_rows", []() { return static_cast<int64_t>(kMaxRows); },
          "Maximum rows M of one fused call");
    m.def("kernel_min_rows", []() { return static_cast<int64_t>(kMinRows); },
          "Minimum rows M of one fused call");
    m.def("kernel_rows_align", []() { return static_cast<int64_t>(kInlineRowsAlign); },
          "Row alignment requirement of M");
}
