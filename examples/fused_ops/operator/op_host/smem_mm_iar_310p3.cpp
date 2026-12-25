
#include "../op_kernel/smem_mm_iar_310p3_inline_layout.h"
#include "register/op_def_registry.h"


namespace optiling {
// 8 个 AICore 两两分列。组内各核轮流发起 GET，每核至多负责一包。
// 对称池需要容纳两个局部积缓冲区、通知区、接收区以及 MemFabric 的队列。
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
  SmemMmIar310p3TilingData *tiling = context->GetTilingData<SmemMmIar310p3TilingData>();
  const auto* attrs = context->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const int64_t* v[7] = {};
  for (size_t i = 0; i < 7; ++i) {
    v[i] = attrs->GetInt(i);
    if (v[i] == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }
  tiling->gva = static_cast<uint64_t>(v[0][0]);
  tiling->symm = static_cast<uint64_t>(v[1][0]);
  tiling->statusPtr = static_cast<uint64_t>(v[2][0]);
  tiling->tracePtr = static_cast<uint64_t>(v[3][0]);
  tiling->rank = static_cast<uint32_t>(v[4][0]);
  tiling->epoch = static_cast<uint32_t>(v[5][0]);
  tiling->rows = static_cast<uint32_t>(v[6][0]);
  if (v[4][0] < 0 || v[4][0] > 1 || v[6][0] < kMinRows || v[6][0] > kMaxRows ||
      tiling->rows % kInlineRowsAlign != 0 || !tiling->gva || !tiling->statusPtr ||
      v[1][0] < static_cast<int64_t>(kInlinePoolFloor)) {
    return ge::GRAPH_FAILED;
  }
  context->SetBlockDim(kInlineCores);
  size_t *currentWorkspace = context->GetWorkspaceSizes(1);
  currentWorkspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}


namespace ge {
// InferShape：输出 y 与输入 x 同形状（y = AllReduce(x @ w^T)，矩阵乘不改变行数，
// 列数 K 与 N 相等且都为 2048，故形状直接透传）。
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}
// InferDataType：输出 y 与输入 x 同数据类型（fp16）。
static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return GRAPH_SUCCESS;
}
}

namespace ops {
// NOTE: OP_ADD 注册的算子类型名（ABI）= 类名字符串。CANN GA 运行时的 executor
// 注册表不支持带下划线的算子类型名（实测 snake_case 逐字 rc=161001），故 ABI
// 用 CamelCase：
//   op 类型 SmemMmIar310p3，aclnn 符号
//   aclnnSmemMmIar310p3 / aclnnSmemMmIar310p3GetWorkspaceSize。
// 目录/文件/kernel 入口（smem_mm_iar310p3）/torch op
//（npu_smem_mm_iar_310p3）/vendor（smem_mm_iar_310p3）保持 snake_case。
// x、w 为输入，y 为预分配输出。7 个 int64 属性按 tiling 结构的字段顺序传入。
// 通知、执行序号、收发缓冲区的位置见 smem_mm_iar_310p3_inline_layout.h。
class SmemMmIar310p3 : public OpDef {
public:
    explicit SmemMmIar310p3(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("gva").AttrType(REQUIRED).Int();
        this->Attr("symm").AttrType(REQUIRED).Int();
        this->Attr("statusPtr").AttrType(REQUIRED).Int();
        this->Attr("tracePtr").AttrType(REQUIRED).Int();
        this->Attr("rank").AttrType(REQUIRED).Int();
        this->Attr("epoch").AttrType(REQUIRED).Int();
        this->Attr("rows").AttrType(REQUIRED).Int();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore()
            .SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310p");

    }
};

OP_ADD(SmemMmIar310p3);
}
