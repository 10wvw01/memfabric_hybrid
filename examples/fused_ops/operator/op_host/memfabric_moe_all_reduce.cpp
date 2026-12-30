#include "../op_kernel/memfabric_moe_all_reduce_tiling.h"
#include "register/op_def_registry.h"
#include "wait_windows.h"

namespace {
ge::graphStatus TileTail(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<MemfabricMoeAllReduceTilingData>();
    const auto* attrs = context->GetAttrs();
    if (!tiling || !attrs) return ge::GRAPH_FAILED;
    for (int i = 0; i < 7; ++i) {
        if (!attrs->GetInt(i)) return ge::GRAPH_FAILED;
    }
    tiling->gva = *attrs->GetInt(0);
    tiling->symm = *attrs->GetInt(1);
    tiling->status = *attrs->GetInt(2);
    tiling->rank = *attrs->GetInt(3);
    tiling->rows = *attrs->GetInt(4);
    tiling->parts = *attrs->GetInt(5);
    tiling->prepared = *attrs->GetInt(6);
    if (!tiling->gva || tiling->symm < kTailFloor || !tiling->status || tiling->rank > 1 ||
        tiling->rows < 1024 || tiling->rows > kMaxRows ||
        tiling->rows % (tiling->prepared ? kPreparedRowsAlign : kInlineRowsAlign) ||
        tiling->parts == 0 || tiling->parts > 8 || tiling->prepared > 1) return ge::GRAPH_FAILED;
    if (!ReadWaitWindows(tiling->waitWindows)) return ge::GRAPH_FAILED;
    context->SetBlockDim(kInlineCores);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferTail(gert::InferShapeContext* context)
{
    auto* dst = context->GetOutputShape(0);
    const auto* src = context->GetInputShape(0);
    if (!dst || !src || src->GetDimNum() != 2) return ge::GRAPH_FAILED;
    dst->SetDimNum(2);
    dst->SetDim(0, src->GetDim(0));
    dst->SetDim(1, src->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferTailType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}

namespace ops {
class MemfabricMoeAllReduce : public OpDef {
public:
    explicit MemfabricMoeAllReduce(const char* name) : OpDef(name)
    {
        this->Input("routed").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("shared").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("gva").AttrType(REQUIRED).Int();
        this->Attr("symm").AttrType(REQUIRED).Int();
        this->Attr("status").AttrType(REQUIRED).Int();
        this->Attr("rank").AttrType(REQUIRED).Int();
        this->Attr("rows").AttrType(REQUIRED).Int();
        this->Attr("parts").AttrType(REQUIRED).Int();
        this->Attr("prepared").AttrType(REQUIRED).Int();
        this->SetInferShape(InferTail).SetInferDataType(InferTailType);
        this->AICore().SetTiling(TileTail);
        this->AICore().AddConfig("ascend310p");
    }
};
OP_ADD(MemfabricMoeAllReduce);
}
