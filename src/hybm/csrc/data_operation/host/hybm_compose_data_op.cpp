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
#include "hybm_logger.h"
#include "hybm_data_op_host_shm.h"
#include "hybm_data_op_factory.h"
#include "hybm_compose_data_op.h"

namespace ock {
namespace mf {
namespace {
// 同机共享 DRAM 的 GVA 也是本进程 HVA。异构 G2G 可直接复用 H2G/G2H，保留设备端的拓扑信息。
hybm_data_copy_direction ResolveDualDirection(hybm_data_copy_direction direction) noexcept
{
    if (direction == HYBM_GLOBAL_HOST_TO_GLOBAL_DEVICE) {
        return HYBM_LOCAL_HOST_TO_GLOBAL_DEVICE;
    }
    if (direction == HYBM_GLOBAL_DEVICE_TO_GLOBAL_HOST) {
        return HYBM_GLOBAL_DEVICE_TO_LOCAL_HOST;
    }
    return direction;
}
} // namespace

HostComposeDataOp::HostComposeDataOp(hybm_options options, transport::TransManagerPtr tm,
                                     HybmEntityTagInfoPtr tag) noexcept
    : options_{std::move(options)}, transport_{std::move(tm)}, entityTagInfo_{std::move(tag)}
{}

HostComposeDataOp::~HostComposeDataOp() noexcept {}

Result HostComposeDataOp::Initialize() noexcept
{
    // AI_CORE驱动不走这里的dataOperator
    if (options_.bmType == HYBM_TYPE_AI_CORE_INITIATE) {
        return BM_OK;
    }

    if (options_.bmDataOpType & HYBM_DOP_TYPE_SDMA) {
        sdmaDataOperator_ = DataOperatorFactory::CreateSdmaDataOperator(options_.rankId);
        auto ret = sdmaDataOperator_->Initialize();
        if (ret != BM_OK) {
            BM_LOG_ERROR("SDMA data operator init failed, ret: " << ret << " rankId: " << options_.rankId
                                                                 << " bmDataOpType: " << options_.bmDataOpType);
            sdmaDataOperator_ = nullptr;
            return ret;
        }
    }

    if (options_.bmDataOpType & HYBM_DOP_TYPE_DEVICE_RDMA) {
        devRdmaDataOperator_ = DataOperatorFactory::CreateDevRdmaDataOperator(options_.rankId, transport_);
        auto ret = devRdmaDataOperator_->Initialize();
        if (ret != BM_OK) {
            BM_LOG_ERROR("Device transport data operator init failed, ret:" << ret);
            sdmaDataOperator_ = nullptr;
            devRdmaDataOperator_ = nullptr;
            return ret;
        }
    }

    if (options_.bmDataOpType & (HYBM_DOP_TYPE_DEVICE_URMA | HYBM_DOP_TYPE_DEVICE_UBOE)) {
        devUrmaDataOperator_ = DataOperatorFactory::CreateDevUrmaDataOperator(options_.rankId, transport_);
        auto ret = devUrmaDataOperator_->Initialize();
        if (ret != BM_OK) {
            BM_LOG_ERROR("Device URMA data operator init failed, ret:" << ret);
            sdmaDataOperator_ = nullptr;
            devRdmaDataOperator_ = nullptr;
            devUrmaDataOperator_ = nullptr;
            return ret;
        }
    }

    if (options_.bmDataOpType & (HYBM_DOP_TYPE_HOST_RDMA | HYBM_DOP_TYPE_HOST_URMA | HYBM_DOP_TYPE_HOST_TCP)) {
        hostRdmaDataOperator_ = DataOperatorFactory::CreateHostRdmaDataOperator(options_.rankId, transport_);
        auto ret = hostRdmaDataOperator_->Initialize();
        if (ret != BM_OK) {
            BM_LOG_ERROR("Host RDMA data operator init failed, ret:" << ret);
            sdmaDataOperator_ = nullptr;
            devRdmaDataOperator_ = nullptr;
            devUrmaDataOperator_ = nullptr;
            hostRdmaDataOperator_ = nullptr;
            return ret;
        }
    }

    if (options_.bmDataOpType & HYBM_DOP_TYPE_HOST_SHM) {
        hostRdmaDataOperator_ = DataOperatorFactory::CreateHostShmDataOperator(options_.rankId);
        auto ret = hostRdmaDataOperator_->Initialize();
        if (ret != BM_OK) {
            BM_LOG_ERROR("Host shm data operator init failed, ret:" << ret);
            sdmaDataOperator_ = nullptr;
            devRdmaDataOperator_ = nullptr;
            devUrmaDataOperator_ = nullptr;
            hostRdmaDataOperator_ = nullptr;
            return ret;
        }
    }

    return BM_OK;
}

void HostComposeDataOp::UnInitialize() noexcept
{
    if (hostRdmaDataOperator_ != nullptr) {
        hostRdmaDataOperator_->UnInitialize();
        hostRdmaDataOperator_ = nullptr;
    }
    if (devRdmaDataOperator_ != nullptr) {
        devRdmaDataOperator_->UnInitialize();
        devRdmaDataOperator_ = nullptr;
    }
    if (devUrmaDataOperator_ != nullptr) {
        devUrmaDataOperator_->UnInitialize();
        devUrmaDataOperator_ = nullptr;
    }
    if (sdmaDataOperator_ != nullptr) {
        sdmaDataOperator_->UnInitialize();
        sdmaDataOperator_ = nullptr;
    }
}

Result HostComposeDataOp::DataCopy(hybm_copy_params &params, hybm_data_copy_direction direction,
                                   const ExtOptions &options) noexcept
{
    if (IsLocalDualPool(options_)) {
        direction = ResolveDualDirection(direction);
    }
    auto availableOps = GetPrioritedDataOperators(options, direction);
    if (availableOps.empty()) {
        BM_LOG_ERROR("data copy from rank " << options.srcRankId << " to rank " << options.destRankId
                                            << " no data operator available");
        return BM_INVALID_PARAM;
    }

    Result result = BM_ERROR;
    for (auto &ops : availableOps) {
        BM_LOG_DEBUG("try data copy from rank " << options.srcRankId << " to rank " << options.destRankId
                                                << " with data op " << ops.first << " direction:" << direction);
        hybm_copy_params param2 = params;
        result = ops.second->DataCopy(param2, direction, options);
        if (result == BM_OK) {
            break;
        }

        BM_LOG_WARN("data copy from rank " << options.srcRankId << " to rank " << options.destRankId << " with data op "
                                           << ops.first << " failed " << result);
    }

    if (result != BM_OK) {
        BM_LOG_ERROR("data copy from rank " << options.srcRankId << " to rank " << options.destRankId << " failed "
                                            << result);
    }
    return result;
}

Result HostComposeDataOp::BatchDataCopy(hybm_batch_copy_params &params, hybm_data_copy_direction direction,
                                        const ExtOptions &options) noexcept
{
    if (IsLocalDualPool(options_)) {
        direction = ResolveDualDirection(direction);
    }
    const bool hostShm = IsLocalDualPool(options_) && HostDataOpHostShm::IsSupportedDirection(direction);
    if (!hostShm && AllSupportSdma(options)) {
        return sdmaDataOperator_->BatchDataCopy(params, direction, options);
    }

    // 为每组调用batch_copy
    for (auto &[p2pInfo, indices] : options.groupMap) {
        uint32_t groupSize = indices.size();
        // 为当前组构建临时参数
        std::vector<void *> sources_group(groupSize);
        std::vector<void *> destinations_group(groupSize);
        std::vector<size_t> dataSizes_group(groupSize);
        // 填充组内参数
        for (uint32_t j = 0; j < groupSize; ++j) {
            uint32_t idx = indices[j];
            sources_group[j] = params.sources[idx];
            destinations_group[j] = params.destinations[idx];
            dataSizes_group[j] = params.dataSizes[idx];
        }
        hybm_batch_copy_params copyParams = {sources_group.data(), destinations_group.data(), dataSizes_group.data(),
                                             groupSize};
        ExtOptions copyOptions{};
        copyOptions.srcRankId = p2pInfo.first;
        copyOptions.destRankId = p2pInfo.second;
        copyOptions.stream = options.stream;
        copyOptions.flags = options.flags;
        auto availableOps = GetPrioritedDataOperators(copyOptions, direction);
        if (availableOps.empty()) {
            BM_LOG_ERROR("batch data copy from rank " << options.srcRankId << " to rank " << options.destRankId
                                                      << " no data operator available");
            return BM_INVALID_PARAM;
        }

        BM_LOG_DEBUG("try batch data copy from rank " << options.srcRankId << " to rank " << options.destRankId
                                                      << " with data op " << availableOps.front().first
                                                      << " direction:" << direction);
        // 暂时不做多路径拷贝失败重试,copyParams内容会被BatchDataCopy修改
        auto result = availableOps.front().second->BatchDataCopy(copyParams, direction, copyOptions);
        if (result != BM_OK) {
            BM_LOG_ERROR("data batch copy failed: " << result << " src:" << copyOptions.srcRankId
                                                    << " dest: " << copyOptions.destRankId);
            return result;
        }
    }
    return BM_OK;
}

Result HostComposeDataOp::DataCopyAsync(hybm_copy_params &params, hybm_data_copy_direction direction,
                                        const ExtOptions &options) noexcept
{
    if (IsLocalDualPool(options_)) {
        direction = ResolveDualDirection(direction);
    }
    auto availableOps = GetPrioritedDataOperators(options, direction);
    if (availableOps.empty()) {
        BM_LOG_ERROR("data copy async from rank " << options.srcRankId << " to rank " << options.destRankId
                                                  << " no data operator available");
        return BM_INVALID_PARAM;
    }

    Result result = BM_ERROR;
    for (auto &ops : availableOps) {
        BM_LOG_DEBUG("try data copy async from rank " << options.srcRankId << " to rank " << options.destRankId
                                                      << " with data op " << ops.first << " direction:" << direction);
        result = ops.second->DataCopyAsync(params, direction, options);
        if (result == BM_OK) {
            break;
        }

        BM_LOG_ERROR("data copy async from rank " << options.srcRankId << " to rank " << options.destRankId
                                                  << " with data op " << ops.first << " failed " << result);
    }
    return result;
}

Result HostComposeDataOp::QuantCopy(hybm_quant_copy_params &params) noexcept
{
    if (sdmaDataOperator_ == nullptr) {
        BM_LOG_ERROR("SDMA data operator not exist.");
        return BM_ERROR;
    }
    return sdmaDataOperator_->QuantCopy(params);
};

Result HostComposeDataOp::Wait(int32_t waitId) noexcept
{
    // HOST_SHM 在拷贝返回前已同步完成，无需创建 SDMA 算子。
    if (options_.bmDataOpType == HYBM_DOP_TYPE_HOST_SHM && hostRdmaDataOperator_ != nullptr) {
        return hostRdmaDataOperator_->Wait(waitId);
    }
    if (sdmaDataOperator_ == nullptr) {
        BM_LOG_ERROR("SDMA data operator not exist.");
        return BM_ERROR;
    }

    return sdmaDataOperator_->Wait(waitId);
}

bool HostComposeDataOp::AllSupportSdma(const ExtOptions &options) noexcept
{
    if (sdmaDataOperator_ == nullptr) {
        return false;
    }

    for (auto &[p2pInfo, indices] : options.groupMap) {
        auto opTypes = entityTagInfo_->GetRank2RankOpType(p2pInfo.first, p2pInfo.second);
        if (!(opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_SDMA))) {
            return false;
        }
    }
    return true;
}

HostComposeDataOp::DataOperators HostComposeDataOp::GetPrioritedDataOperators(
    const ExtOptions &options, hybm_data_copy_direction direction) noexcept
{
    HostComposeDataOp::DataOperators dataOperators;
    auto opTypes = entityTagInfo_->GetRank2RankOpType(options.srcRankId, options.destRankId);
    // 双池中同一对 rank 支持两种算子，按全局端的内存类型选择，禁止跨池回退。
    if (IsLocalDualPool(options_)) {
        opTypes &= HostDataOpHostShm::IsSupportedDirection(direction) ? HYBM_DOP_TYPE_HOST_SHM : HYBM_DOP_TYPE_SDMA;
    }
    if (sdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_SDMA)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_SDMA, sdmaDataOperator_);
    }

    if (devRdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_RDMA)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_DEVICE_RDMA, devRdmaDataOperator_);
    }

    if (devUrmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_URMA)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_DEVICE_URMA, devUrmaDataOperator_);
    }

    if (devUrmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_DEVICE_UBOE)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_DEVICE_UBOE, devUrmaDataOperator_);
    }

    if (hostRdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_RDMA)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_HOST_RDMA, hostRdmaDataOperator_);
    }

    if (hostRdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_URMA)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_HOST_URMA, hostRdmaDataOperator_);
    }

    if (hostRdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_TCP)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_HOST_TCP, hostRdmaDataOperator_);
    }

    if (hostRdmaDataOperator_ != nullptr && (opTypes & static_cast<uint32_t>(HYBM_DOP_TYPE_HOST_SHM)) != 0U) {
        dataOperators.emplace_back(HYBM_DOP_TYPE_HOST_SHM, hostRdmaDataOperator_);
    }

    return dataOperators;
}
} // namespace mf
} // namespace ock
