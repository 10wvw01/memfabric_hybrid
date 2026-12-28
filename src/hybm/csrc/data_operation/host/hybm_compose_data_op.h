/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef MEMFABRIC_HYBRID_HYBM_COMPOSE_DATA_OP_H
#define MEMFABRIC_HYBRID_HYBM_COMPOSE_DATA_OP_H

#include <cstdint>
#include <shared_mutex>
#include <vector>

#include "hybm_define.h"
#include "hybm_entity_tag_info.h"
#include "hybm_data_operator.h"
#include "hybm_transport_manager.h"

namespace ock {
namespace mf {
// 仅用于同机 BM 单实体双池的内部路由，外部仍传入一个数据操作类型。
constexpr auto DUAL_POOL_OPS = static_cast<hybm_data_op_type>(HYBM_DOP_TYPE_SDMA | HYBM_DOP_TYPE_HOST_SHM);

class HostComposeDataOp : public DataOperator {
public:
    HostComposeDataOp(hybm_options options, transport::TransManagerPtr tm,
                      HybmEntityTagInfoPtr tag, bool localDualPool = false) noexcept;
    ~HostComposeDataOp() noexcept override;

    Result Initialize() noexcept override;
    void UnInitialize() noexcept override;
    void CleanUp() noexcept override;
    Result DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                    const ExtOptions &options) noexcept override;
    Result BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                         const ExtOptions &options) noexcept override;
    Result DataCopyAsync(hybm_copy_params &params, hybm_data_copy_direction direction,
                         const ExtOptions &options) noexcept override;
    void CacheRankProtocols(uint32_t rankId, const std::vector<uint32_t> &protocols) override;
    Result Wait(int32_t waitId) noexcept override;
    Result WaitBeforeUnmap() noexcept override
    {
        return sdmaDataOperator_ ? sdmaDataOperator_->WaitBeforeUnmap() : BM_OK;
    }

    void TransformVa(void *&src, void *&dst, hybm_data_copy_direction direction) noexcept override
    {
        return;
    }
    // 转发给内部算子：SDMA 的 imported gva 翻译需按实体域解析（多实体同址共存）
    void SetImportedGvaResolver(std::function<uint64_t(uint64_t)> resolver) noexcept override
    {
        importedGvaResolver_ = resolver;
        if (sdmaDataOperator_ != nullptr) {
            sdmaDataOperator_->SetImportedGvaResolver(resolver);
        }
    }

private:
    static_assert(HYBM_DOP_TYPE_DEFAULT == 0, "default op type is used as rank protocol sentinel");
    static_assert(HYBM_DOP_TYPE_BUTT <= 512, "sparse operator lookup array is too large");

    using DataOperators = std::vector<std::pair<hybm_data_op_type, DataOperatorPtr>>;
    DataOperatorPtr ResolveDualPoolOperator(hybm_data_copy_direction &direction) const noexcept;
    DataOperators GetPrioritedDataOperators(const ExtOptions &options) noexcept;
    DataOperatorPtr FindOperatorByType(hybm_data_op_type opType) const noexcept;
    bool AllSupportSdma(const ExtOptions &options) noexcept;
    bool AllPreferDeviceUrma(const ExtOptions &options) noexcept;
    Result BatchDataCopyByGroup(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                const ExtOptions &options) noexcept;

private:
    const hybm_options options_;
    const bool localDualPool_;
    const transport::TransManagerPtr transport_;
    HybmEntityTagInfoPtr entityTagInfo_;
    DataOperatorPtr sdmaDataOperator_;
    // DEVICE_RDMA 的 DataOp（DataOpDeviceRDMA）：老 native RDMA 与新 HCOMM（CANN 9.1+）共用，
    // 经 TransportManager 基类虚接口与具体传输解耦
    DataOperatorPtr devRdmaDataOperator_;
    // DEVICE_URMA 同样基于 HCOMM 实现（与 devRdmaDataOperator_ 同源，仅传输协议不同）
    DataOperatorPtr devUrmaDataOperator_;
    DataOperatorPtr hostRdmaDataOperator_;
    DataOperatorPtr hostShmDataOperator_;
    DataOperatorPtr dataOperators_[HYBM_DOP_TYPE_BUTT] = {};
    mutable std::shared_mutex rankProtocolsMutex_;
    hybm_data_op_type rankProtocols_[RANK_MAX][EXPORT_INFO_MAX_LAYER_COUNT] = {};
};
} // namespace mf
} // namespace ock
#endif // MEMFABRIC_HYBRID_HYBM_COMPOSE_DATA_OP_H
