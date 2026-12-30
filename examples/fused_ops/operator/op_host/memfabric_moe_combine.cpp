#include "../op_kernel/memfabric_moe_combine_tiling.h"
#include "register/op_def_registry.h"
#include "wait_windows.h"

namespace {
bool ValidShapes(gert::TilingContext *context, int64_t rows, int64_t expertRows)
{
    for (int i = 0; i < 5; ++i) {
        if (!context->GetInputShape(i))
            return false;
    }
    const auto &down = context->GetInputShape(0)->GetStorageShape();
    const auto &shared = context->GetInputShape(1)->GetStorageShape();
    const auto &gate = context->GetInputShape(2)->GetStorageShape();
    const auto &index = context->GetInputShape(3)->GetStorageShape();
    const auto &probs = context->GetInputShape(4)->GetStorageShape();
    return down.GetDimNum() == 2 && down.GetDim(0) == expertRows && down.GetDim(1) == kWidth &&
           shared.GetDimNum() == 2 && shared.GetDim(0) == rows && shared.GetDim(1) == kWidth &&
           gate.GetShapeSize() == rows && index.GetShapeSize() == rows * kTopK && probs.GetDimNum() == 2 &&
           probs.GetDim(0) == rows && probs.GetDim(1) == kTopK;
}

ge::graphStatus TileCombine(gert::TilingContext *context)
{
    auto *td = context->GetTilingData<MemfabricMoeCombineTilingData>();
    auto *attrs = context->GetAttrs();
    int64_t a[9]{};
    for (int i = 0; i < 9; ++i) {
        if (!td || !attrs || !attrs->GetInt(i)) {
            std::fprintf(stderr, "ERROR: Missing MemfabricMoeCombine tiling or attribute %d\n", i);
            return ge::GRAPH_FAILED;
        }
        a[i] = *attrs->GetInt(i);
    }
    const auto rows = a[4], experts = a[5], parts = a[6], mode = a[7], layout = a[8];
    const bool local = mode == kLocalOnly;
    if (rows < (local ? kInlineRowsAlign : kMinRows) || rows > kMaxRows || rows % kInlineRowsAlign ||
        experts < rows * kTopK || experts > kMaxRows * kTopK || experts % kTopK || parts < 1 || parts > kInlineCores ||
        mode < 0 || mode > kReadyGet || layout < 0 || layout > kDecreasingRows || (local && parts != 1) ||
        (!local && (!a[0] || a[1] < static_cast<int64_t>(kTailFloor) || !a[2] || a[3] < 0 || a[3] > 1)) ||
        !ValidShapes(context, rows, experts)) {
        std::fprintf(stderr,
                     "ERROR: Invalid MoE tensors or settings rows=%ld experts=%ld parts=%ld mode=%ld rank=%ld\n", rows,
                     experts, parts, mode, a[3]);
        return ge::GRAPH_FAILED;
    }
    td->gva = a[0];
    td->symm = a[1];
    td->status = a[2];
    td->rank = a[3];
    td->rows = rows;
    td->expertRows = experts;
    td->parts = parts;
    td->mode = mode;
    td->layout = layout;
    if (!ReadWaitWindows(td->waitWindows))
        return ge::GRAPH_FAILED;
    context->SetBlockDim(kInlineCores);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferCombine(gert::InferShapeContext *context)
{
    auto *dst = context->GetOutputShape(0);
    const auto *shared = context->GetInputShape(1);
    if (!dst || !shared || shared->GetDimNum() != 2) {
        std::fprintf(stderr, "ERROR: Expected a shared expert output matrix\n");
        return ge::GRAPH_FAILED;
    }
    *dst = *shared;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferCombineType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class MemfabricMoeCombine : public OpDef {
public:
    explicit MemfabricMoeCombine(const char *name) : OpDef(name)
    {
        this->Input("down")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("shared")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gate")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("inverse")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("probs")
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
        this->Attr("status").AttrType(REQUIRED).Int();
        this->Attr("rank").AttrType(REQUIRED).Int();
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("expertRows").AttrType(REQUIRED).Int();
        this->Attr("parts").AttrType(REQUIRED).Int();
        this->Attr("mode").AttrType(REQUIRED).Int();
        this->Attr("layout").AttrType(REQUIRED).Int();
        this->SetInferShape(InferCombine).SetInferDataType(InferCombineType);
        this->AICore().SetTiling(TileCombine);
        this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(MemfabricMoeCombine);
} // namespace ops
