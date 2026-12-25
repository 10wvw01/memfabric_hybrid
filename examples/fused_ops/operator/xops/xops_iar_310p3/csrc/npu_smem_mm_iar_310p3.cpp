// 310P prefill 支持两种提交方式。常驻 SDMA 路径沿用 torch 自定义算子，
// 按需服务可复用同一会话、同一行数的 ACLNN 执行器。两者都在 PyTorch
// 的提交回调中依次记录通信通知、发射算子，避免越过前面未提交的任务。
#include <torch/library.h>

#include <torch/extension.h>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <torch_npu/csrc/core/npu/NPUGraphsUtils.h>

#include "ops_common.h"
#include "tp2_projection_layout.h"

namespace custom {
namespace {
using Submit = int32_t (*)(void *, uint64_t, uint32_t);

Submit getSubmit()
{
    const char *value = std::getenv("MF_SDMA_ORCH_ON_DEMAND");
    if (value == nullptr || std::strcmp(value, "1") != 0) {
        return nullptr;
    }
    // 只访问建池时已加载的库，防止与另一份 SDK 共享错误的进程状态。
    void *lib = dlopen("libmf_hybm_core.so", RTLD_LAZY | RTLD_NOLOAD);
    TORCH_CHECK(lib != nullptr, "MemFabric host library not loaded");
    auto submit = reinterpret_cast<Submit>(dlsym(lib, "hybm_sdma_submit_window"));
    dlclose(lib);
    TORCH_CHECK(submit != nullptr, "MemFabric host library lacks hybm_sdma_submit_window");
    return submit;
}

struct TransferWindow {
    Submit submit;
    uint64_t base;
    uint32_t count;

    void operator()(void *stream) const
    {
        if (submit != nullptr) {
            int32_t ret = submit(stream, base, count);
            TORCH_CHECK(ret == 0, "MemFabric SDMA submission failed, ret=", ret);
        }
    }
};

TransferWindow prepareWindow(int64_t base, int64_t rows)
{
    static const auto submit = getSubmit();
    if (submit == nullptr) {
        return {nullptr, 0, 0};
    }
    TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                "Use resident SDMA when capturing the fused prefill operator");
    TORCH_CHECK(rows >= kMinRows && rows <= kMaxRows && rows % kInlineRowsAlign == 0, "Invalid rows");
    // 每个分组包含一条就绪通知和一次 GET，尾组同样有两条请求。
    const auto packets = tp2_projection_packets(static_cast<uint32_t>(rows));
    return {submit, static_cast<uint64_t>(base), packets * 2U};
}

using SizeFn = int (*)(const aclTensor *, const aclTensor *, int64_t, int64_t, int64_t, int64_t,
                       int64_t, int64_t, int64_t, const aclTensor *, uint64_t *, aclOpExecutor **);
using RebindFn = int (*)(aclOpExecutor *, size_t, aclTensor *, void *);
using ExecutorFn = int (*)(aclOpExecutor *);

// 一个计划仅在该会话内复用。设备端在每次实际执行时分配通信序号。
struct PrefillApi {
    _aclCreateTensor create = GET_OP_API_FUNC(aclCreateTensor);
    _aclDestroyTensor destroy = GET_OP_API_FUNC(aclDestroyTensor);
    SizeFn prepare = reinterpret_cast<SizeFn>(GetOpApiFuncAddr("aclnnSmemMmIar310p3GetWorkspaceSize"));
    OpApiFunc launch = reinterpret_cast<OpApiFunc>(GetOpApiFuncAddr("aclnnSmemMmIar310p3"));
    ExecutorFn enable = reinterpret_cast<ExecutorFn>(GetOpApiFuncAddr("aclSetAclOpExecutorRepeatable"));
    ExecutorFn release = reinterpret_cast<ExecutorFn>(GetOpApiFuncAddr("aclDestroyAclOpExecutor"));
    RebindFn input = reinterpret_cast<RebindFn>(GetOpApiFuncAddr("aclSetInputTensorAddr"));
    RebindFn output = reinterpret_cast<RebindFn>(GetOpApiFuncAddr("aclSetOutputTensorAddr"));

    PrefillApi()
    {
        TORCH_CHECK(create && destroy && prepare && launch && enable && release && input && output,
                    "Incomplete ACLNN repeat interface");
    }
};

struct PrefillPlan : public std::enable_shared_from_this<PrefillPlan> {
    static const PrefillApi& api()
    {
        static const PrefillApi functions;
        return functions;
    }

    PrefillPlan(int64_t base, int64_t size, int64_t code, int64_t marks, int64_t local, int64_t m)
        : window(prepareWindow(base, m)), gva(base), symm(size), status(code), trace(marks), rank(local), rows(m)
    {
        TORCH_CHECK(m >= kMinRows && m <= kMaxRows && m % kInlineRowsAlign == 0, "Invalid prefill rows");
        api();
    }

    PrefillPlan(const PrefillPlan&) = delete;
    PrefillPlan& operator=(const PrefillPlan&) = delete;

    ~PrefillPlan()
    {
        if (executor != nullptr) {
            api().release(executor);
        }
        for (auto *t : desc) {
            if (t != nullptr) {
                api().destroy(t);
            }
        }
    }

    void prepare(void *x, void *w, void *y)
    {
        // 权重实际为 FRACTAL_NZ。与下方 torch 实现一样，描述符使用 OpDef 声明的 ND。
        const int64_t width = kWidth;
        const int64_t stride[2] = {width, 1};
        const int64_t in[2] = {rows, width};
        const int64_t wt[2] = {width, width};
        desc[0] = api().create(in, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, in, 2, x);
        desc[1] = api().create(wt, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, wt, 2, w);
        desc[2] = api().create(in, 2, ACL_FLOAT16, stride, 0, ACL_FORMAT_ND, in, 2, y);
        TORCH_CHECK(desc[0] && desc[1] && desc[2], "Cannot prepare FP16 tensors");
        uint64_t bytes = 0;
        int ret = api().prepare(desc[0], desc[1], gva, symm, status, trace, rank, 1, rows, desc[2], &bytes, &executor);
        TORCH_CHECK(ret == 0 && executor && bytes == 0, "Unexpected prefill workspace, ret=", ret, ", bytes=", bytes);
        ret = api().enable(executor);
        TORCH_CHECK(ret == 0, "Cannot reuse prefill executor, ret=", ret);
    }

    int run(void *x, void *w, void *y, aclrtStream stream)
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (executor == nullptr) {
            prepare(x, w, y);
        } else {
            TORCH_CHECK(api().input(executor, 0, desc[0], x) == 0 &&
                        api().input(executor, 1, desc[1], w) == 0 &&
                        api().output(executor, 0, desc[2], y) == 0, "Cannot update prefill addresses");
        }
        window(stream);
        int ret = api().launch(nullptr, 0, executor, stream);
        TORCH_CHECK(ret == 0, "Prefill launch failed, ret=", ret);
        return ret;
    }

    void submit(const at::Tensor& x, const at::Tensor& w, const at::Tensor& y)
    {
        TORCH_CHECK(x.device() == y.device() && x.device() == w.device() &&
                    x.device().type() == c10::DeviceType::PrivateUse1 &&
                    x.get_device() == c10_npu::getCurrentNPUStream().device_index(),
                    "Mismatched NPU tensors");
        TORCH_CHECK(x.is_contiguous() && y.is_contiguous() && x.sizes() == y.sizes() && x.dim() == 2 &&
                    x.size(0) == rows && x.size(1) == kWidth && w.dim() == 2 && w.size(0) == kWidth &&
                    w.size(1) == kWidth && x.scalar_type() == at::kHalf && w.scalar_type() == at::kHalf &&
                    y.scalar_type() == at::kHalf, "Invalid prefill input");
        TORCH_CHECK(c10_npu::currentStreamCaptureStatusMayInitCtx() == c10_npu::CaptureStatus::None,
                    "Captured prefill requires the standard resident launch");
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        // data_ptr 已包含张量视图的起始偏移。描述符的 offset 固定为 0。
        auto call = [plan = shared_from_this(), a = x.data_ptr(), b = w.data_ptr(), out = y.data_ptr(), stream]() {
            return plan->run(a, b, out, stream);
        };
        at_npu::native::OpCommand::RunOpApiV2("aclnnSmemMmIar310p3", call);
    }

    // 计划随会话销毁，复用期间这些参数保持不变。只在工作线程中重绑张量地址。
    TransferWindow window;
    int64_t gva, symm, status, trace, rank, rows;
    std::mutex mutex;
    aclTensor *desc[3] = {};
    aclOpExecutor *executor = nullptr;
};
}  // namespace

void bindPrefill(pybind11::module_& m)
{
    pybind11::class_<PrefillPlan, std::shared_ptr<PrefillPlan>>(m, "PrefillPlan")
        .def(pybind11::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>())
        .def("submit", &PrefillPlan::submit);
}

// npu_smem_mm_iar_310p3：宿主侧算子入口。
// x 为本 rank 激活（ND fp16），w 为本 rank 权重分片（物理 NZ 布局），
// y 由调用方预分配。7 个 int64 属性原样透传给 aclnn，不做加工
// 算子按输入行数和 tile 数计算 SDMA 请求长度。
at::Tensor npu_smem_mm_iar_310p3(const at::Tensor& x, const at::Tensor& w, at::Tensor& y,
                                 int64_t gva, int64_t symm,
                                 int64_t statusPtr, int64_t tracePtr, int64_t rank,
                                 int64_t epoch, int64_t rows)
{
    const auto window = prepareWindow(gva, rows);
    // w 的物理布局是 FRACTAL_NZ（npu_format_cast(29) 的产物），但 OpDef 原型
    // 声明为 ND，且 torch_npu 的 ConvertType 无法为“ND 标记 + NZ 存储”的组合
    // 构造 aclTensor。这里手工构造 aclTensor：逻辑 shape/strides 按 ND 填写，
    // 存储基址指向 NZ 物理数据；kernel 侧只消费全局内存基址，不检查布局。
    // EXEC_NPU_CMD_V1 结束时经 ReleaseConvertTypes 调 aclDestroyTensor 释放。
    static const auto aclCreateTensorFn = GET_OP_API_FUNC(aclCreateTensor);
    TORCH_CHECK(aclCreateTensorFn != nullptr, "aclCreateTensor not found");
    const int64_t n = w.size(0), k = w.size(1);
    const int64_t dims[2] = {n, k};
    const int64_t strides[2] = {k, 1};
    aclTensor *w_acl = aclCreateTensorFn(dims, 2, ACL_FLOAT16, strides, 0,
                                         ACL_FORMAT_ND, dims, 2,
                                         const_cast<void *>(w.const_data_ptr()));
    TORCH_CHECK(w_acl != nullptr, "aclCreateTensor(w) failed");
    EXEC_NPU_CMD_V1(aclnnSmemMmIar310p3, window, x, w_acl, gva, symm,
                   statusPtr, tracePtr, rank, epoch, rows, y);
    return y;
}

// npu_smem_mm_iar_310p3_meta：torch.compile / Meta 模式下的形状推导函数。
// 输出 y 由调用方预分配且形状不变，直接原样返回即可。
at::Tensor npu_smem_mm_iar_310p3_meta(const at::Tensor& x, const at::Tensor& w,
                                     at::Tensor& y,
                                     int64_t gva, int64_t symm,
                                     int64_t statusPtr, int64_t tracePtr,
                                     int64_t rank, int64_t epoch, int64_t rows)
{
    return y;
}

}  // namespace custom

// 下方两个 TORCH_LIBRARY_IMPL 分别把宿主实现挂到 NPU 后端（PrivateUse1）
// 与 Meta 后端（形状推导）。
TORCH_LIBRARY_IMPL(custom, PrivateUse1, m)
{
    m.impl("npu_smem_mm_iar_310p3", &custom::npu_smem_mm_iar_310p3);
}

TORCH_LIBRARY_IMPL(custom, Meta, m)
{
    m.impl("npu_smem_mm_iar_310p3", &custom::npu_smem_mm_iar_310p3_meta);
}
#include "prefill_310p.h"
