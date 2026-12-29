/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE // dladdr(GNU 扩展, 构建系统可能已定义)
#endif
#include "hybm_sdma_orchestrator.h"

#include <cctype>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>
#include "mf_scope_guard.h"
#include <set>
#include <string>
#include <unistd.h>

#include <sys/file.h>
#include <sys/stat.h>

#include "vendor/vendor_api.h"
#include "mf_env_define.h"

namespace ock {
namespace mf {
namespace {
constexpr uint32_t HYBM_SDMA_ORCH_KFC_TIMEOUT_S = 25;  /* KFC 设备 shell 命令超时(部署链专用) */
constexpr char HYBM_SDMA_ORCH_FUNC_NAME[] = "HybmSdmaOrchEpoch"; /* epoch 消费 kernel 入口符号 */
constexpr char HYBM_SDMA_ORCH_DEFAULT_JSON[] = "libmf_sdma_orch_launch.json";
constexpr char HYBM_SDMA_ORCH_CUST_JSON[] = "libmf_sdma_orch.json";  /* CUST 迁移 json 名(与 launch json 同目录) */
constexpr char HYBM_SDMA_ORCH_CUST_SO[] = "libmf_sdma_orch.so";      /* host 侧 kernel so 名(CUST 迁移源) */
/* CP1 搜索路径(实测: 每卡独立设备 OS 文件系统, 须在本卡设备上部署) */
constexpr char HYBM_SDMA_ORCH_DEV_SEARCH_DIR[] = "/usr/lib64/aicpu_kernels/0/aicpu_kernels_device";
constexpr char HYBM_SDMA_ORCH_DEPLOY_LOCK[] = "/tmp/.mf_sdma_orch_deploy.lock"; /* 部署互斥锁(host 侧) */
constexpr uint32_t HYBM_SDMA_ORCH_CMD_BUF_SIZE = 512; /* KFC 命令缓冲尺寸(命令为受控常量拼接) */
/* AICPU任务异常也可能来自system丢失退出状态，须另行确认命令实际结果。 */
constexpr int32_t HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED = 507018;

Result LoadCpuKernelBinary(const char *path, aclrtBinHandle &handle)
{
    aclrtBinaryLoadOption loadOption{};
    loadOption.type = aclrtBinaryLoadOptionType::ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
    loadOption.value.cpuKernelMode = 0; /* mode=0: 走 CP1 搜索路径(A.4-3) */
    aclrtBinaryLoadOptions loadOptions{};
    loadOptions.options = &loadOption;
    loadOptions.numOpt = 1;
    return VendorApi::Api()->BinaryLoadFromFile(path, &loadOptions, &handle);
}
} // namespace

/* 安装前缀自动发现: 本 so 所在目录(如 <prefix>/lib64)的同级 hybm/aicpu_kernel 下
 * 找 launch json(so→<prefix>/lib64, json→<prefix>/hybm/aicpu_kernel)。
 * 命中返回绝对路径, 未命中返回空串(调用方继续回退 CWD)。 */
static std::string FindInstalledJson()
{
    Dl_info info = {};
    if (dladdr(reinterpret_cast<void *>(&SdmaOrchestrator::GetInstance), &info) == 0 || info.dli_fname == nullptr) {
        return "";
    }
    std::string soDir(info.dli_fname);
    auto pos = soDir.find_last_of('/');
    if (pos == std::string::npos) {
        return "";
    }
    soDir.resize(pos);
    char resolved[PATH_MAX] = {0};
    for (const auto *dir : {"/../hybm/aicpu_kernel/", "/../_kernel/hybm/", "/../aicpu_kernel/"}) {
        const std::string candidate = soDir + dir + HYBM_SDMA_ORCH_DEFAULT_JSON;
        if (realpath(candidate.c_str(), resolved) != nullptr && access(resolved, R_OK) == 0) {
            return std::string(resolved);
        }
    }
    return "";
}

/* 同 Host 的迁移和复制串行执行，避免多个进程混用 CUST 临时文件。 */
class DeployFlockGuard {
public:
    /* O_NOFOLLOW: 拒绝跟随预置符号链接(防锁文件劫持); O_CLOEXEC: 子进程不继承;
     * 0600: 属主读写 */
    DeployFlockGuard()
        : fd_(open(HYBM_SDMA_ORCH_DEPLOY_LOCK, O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600))
    {
        if (fd_ < 0) {
            BM_LOG_ERROR("deploy lock open failed, errno: " << errno);
            return;
        }
        if (flock(fd_, LOCK_EX) != 0) {
            BM_LOG_ERROR("deploy lock acquire failed, errno: " << errno);
            (void)close(fd_);
            fd_ = -1;
        }
    }
    bool Valid() const
    {
        return fd_ >= 0;
    }
    ~DeployFlockGuard()
    {
        if (fd_ >= 0) {
            (void)flock(fd_, LOCK_UN);
            (void)close(fd_);
        }
    }
private:
    int fd_; // -1 = 未持锁
};

/* 取路径目录部分(最后一个 '/' 之前; 无 '/' 返回空串) */
static std::string DirOf(const std::string &path)
{
    auto pos = path.find_last_of('/');
    return (pos == std::string::npos) ? std::string() : path.substr(0, pos);
}

/* 读取构建产物的 kernelSo，运行时替换为本次加载的独立文件名。 */
static std::string ExtractDeviceSoName(const std::string &content)
{
    auto pos = content.find("\"kernelSo\"");
    if (pos == std::string::npos) {
        return "";
    }
    auto colon = content.find(':', pos);
    auto start = (colon == std::string::npos) ? colon : content.find('"', colon);
    auto end = (start == std::string::npos) ? start : content.find('"', start + 1);
    return (end == std::string::npos) ? "" : content.substr(start + 1, end - start - 1);
}

/* deviceSoName 白名单校验(仅 [A-Za-z0-9._-], 长度 1~64): 名字拼入 KFC 命令串经
 * 设备 OS system() 执行——不做校验存在 shell 注入风险; json 由本仓构建产出,
 * 校验是纵深防御 */
static bool IsValidDeviceSoName(const std::string &name)
{
    if (name.empty() || name.size() > 64) {
        return false;
    }
    for (char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '.' && c != '_' && c != '-') {
            return false;
        }
    }
    return true;
}

static bool HasOrchestratorArtifacts(const std::filesystem::path &directory)
{
    const char *names[] = {HYBM_SDMA_ORCH_CUST_SO, HYBM_SDMA_ORCH_CUST_JSON, HYBM_SDMA_ORCH_DEFAULT_JSON};
    for (const auto *name : names) {
        const auto file = directory / name;
        std::error_code error;
        if (!std::filesystem::is_regular_file(file, error) || access(file.c_str(), R_OK) != 0) {
            return false;
        }
    }
    return true;
}

static Result FindOrchestratorJson(const std::string &directory, std::string &jsonPath)
{
    std::error_code error;
    const auto root = std::filesystem::canonical(directory, error);
    if (error || !std::filesystem::is_directory(root, error)) {
        BM_LOG_ERROR("invalid MF_SDMA_ORCH_DIR: " << directory << " error: " << error.message());
        return BM_FILE_NOT_ACCESS;
    }
    std::set<std::string> matches;
    // 子目录符号链接不递归跟随，避免循环和同一安装目录被重复发现。
    std::filesystem::recursive_directory_iterator current(root, error), end;
    for (; !error && current != end; current.increment(error)) {
        const auto &path = current->path();
        if (path.filename() == HYBM_SDMA_ORCH_DEFAULT_JSON && HasOrchestratorArtifacts(path.parent_path())) {
            matches.insert(path.string());
        }
    }
    if (error) {
        BM_LOG_ERROR("scan MF_SDMA_ORCH_DIR failed, directory: " << directory << " error: " << error.message());
        return BM_FILE_NOT_ACCESS;
    }
    if (matches.size() != 1) {
        BM_LOG_ERROR("MF_SDMA_ORCH_DIR requires one complete artifact directory, root: " << directory
                     << " matches: " << matches.size() << " required: " << HYBM_SDMA_ORCH_CUST_SO << ", "
                     << HYBM_SDMA_ORCH_CUST_JSON << ", " << HYBM_SDMA_ORCH_DEFAULT_JSON);
        for (const auto &match : matches) {
            BM_LOG_ERROR("SDMA artifact candidate: " << match);
        }
        return BM_FILE_NOT_ACCESS;
    }
    jsonPath = *matches.begin();
    BM_LOG_INFO("SDMA artifacts found under MF_SDMA_ORCH_DIR, launch json: " << jsonPath);
    return BM_OK;
}

Result SdmaOrchestrator::ResolveOrchestratorJson(const std::string &directory, std::string &jsonPath)
{
    jsonPath.clear();
    if (!directory.empty()) {
        return FindOrchestratorJson(directory, jsonPath);
    }
    std::string candidate = FindInstalledJson();
    if (candidate.empty()) {
        candidate = HYBM_SDMA_ORCH_DEFAULT_JSON;
    }
    char resolved[PATH_MAX] = {0};
    if (realpath(candidate.c_str(), resolved) == nullptr || access(resolved, R_OK) != 0) {
        BM_LOG_ERROR("sdma orchestrator json not accessible: " << candidate
                     << " (set MF_SDMA_ORCH_DIR)");
        return BM_FILE_NOT_ACCESS;
    }
    jsonPath = resolved;
    return BM_OK;
}

Result SdmaOrchestrator::LoadOrchestratorKernel()
{
    std::string jsonPath;
    auto ret = ResolveOrchestratorJson(env::MF_SDMA_ORCH_DIR, jsonPath);
    if (ret != BM_OK) {
        return ret;
    }
    std::string runtimeJson;
    ret = PrepareRuntimeJson(jsonPath, runtimeJson);
    if (ret != BM_OK) {
        return ret;
    }
    ret = DeployOrchestratorKernel(DirOf(jsonPath), runtimeJson);
    (void)unlink(runtimeJson.c_str());
    return ret;
}

Result SdmaOrchestrator::PrepareRuntimeJson(const std::string &jsonPath, std::string &runtimeJson)
{
    std::ifstream input(jsonPath);
    if (!input) {
        BM_LOG_ERROR("open launch json failed, path: " << jsonPath);
        return BM_FILE_NOT_ACCESS;
    }
    std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto sourceName = ExtractDeviceSoName(content);
    if (!IsValidDeviceSoName(sourceName) || content.find_last_of('}') == std::string::npos) {
        BM_LOG_ERROR("invalid launch json or kernelSo, path: " << jsonPath);
        return BM_INVALID_PARAM;
    }
    const auto field = content.find("\"kernelSo\"");
    const auto namePos = content.find('"', content.find(':', field)) + 1;
    hostPid_ = 0;
    const auto pidRet = VendorApi::Api()->DeviceGetBareTgid(&hostPid_);
    if (pidRet != BM_OK || hostPid_ == 0) {
        BM_LOG_ERROR("resolve deployment host pid failed, ret: " << pidRet << " hostPid: " << hostPid_
                                                                 << " deviceId: " << devId_);
        hostPid_ = 0;
        return BM_DL_FUNCTION_FAILED;
    }
    BM_LOG_INFO("deployment pid mapping, localPid: " << getpid() << " hostPid: " << hostPid_);
    std::string path = "/tmp/libmf_sdma_orch_" + std::to_string(hostPid_) + "_XXXXXX.json";
    int fd = mkstemps(&path[0], 5);
    if (fd < 0) {
        BM_LOG_ERROR("create runtime launch json failed, errno: " << errno);
        return BM_FILE_NOT_ACCESS;
    }
    const auto base = path.substr(path.find_last_of('/') + 1);
    deviceSoName_ = base.substr(0, base.size() - 5) + ".so";
    content.replace(namePos, sourceName.size(), deviceSoName_);
    const auto end = content.find_last_of('}');
    content.insert(end, ",\"HybmSdmaVerifyDeploy\":{\"opInfo\":{\"opKernelLib\":\"KFCKernel\",\"kernelSo\":\"" +
                            deviceSoName_ + "\",\"functionName\":\"HybmSdmaVerifyDeploy\"}}");
    const bool written = write(fd, content.data(), content.size()) == static_cast<ssize_t>(content.size());
    const int closeRet = close(fd);
    if (!written || closeRet != 0) {
        BM_LOG_ERROR("write runtime launch json failed, path: " << path << " errno: " << errno);
        (void)unlink(path.c_str());
        return BM_FILE_NOT_ACCESS;
    }
    runtimeJson = path;
    return BM_OK;
}

Result SdmaOrchestrator::TryLoadKernel(const std::string &jsonPath)
{
    auto ret = LoadCpuKernelBinary(jsonPath.c_str(), binHandle_);
    if (ret != BM_OK) { // 设备侧文件缺失或 json 问题(日志由调用方分层记录)
        return ret;
    }
    return VendorApi::Api()->BinaryGetFunction(binHandle_, HYBM_SDMA_ORCH_FUNC_NAME, &funcHandle_);
}

Result SdmaOrchestrator::DeployOrchestratorKernel(const std::string &kernelDir, const std::string &launchJsonPath)
{
    DeployFlockGuard lock;
    if (!lock.Valid()) {
        return BM_ERROR;
    }
    const std::string dst = std::string(HYBM_SDMA_ORCH_DEV_SEARCH_DIR) + "/" + deviceSoName_;
    deployNonce_ = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    auto ret = BM_OK;
    BM_LOG_INFO("automatic deploy begin, devId: " << devId_ << " dst: " << dst);
    uint64_t soSize = 0;
    ret = MigrateViaCustChannel(kernelDir, soSize);
    if (ret != BM_OK) {
        return ret;
    }
    deviceSoOwned_ = true;
    ret = CopyToSearchPath(deviceSoName_, soSize);
    if (ret != BM_OK && ret != HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
        return ret;
    }
    const bool resultUnconfirmed = ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED;
    ret = TryLoadKernel(launchJsonPath);
    if (ret == BM_OK && resultUnconfirmed) {
        ret = VerifyDeployment(kernelDir + "/" + HYBM_SDMA_ORCH_CUST_SO);
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("deployment load or verification failed, devId: " << devId_ << " dst: " << dst << " ret: " << ret);
    } else {
        BM_LOG_INFO("kernel deployed to CP1 search path, devId: " << devId_ << " nonce: " << deployNonce_
                                                                  << " dst: " << dst);
    }
    return ret;
}

Result SdmaOrchestrator::MigrateViaCustChannel(const std::string &dir, uint64_t &soSize)
{
    const std::string hostSo = dir + "/" + HYBM_SDMA_ORCH_CUST_SO;
    struct stat st = {};
    if (stat(hostSo.c_str(), &st) != 0) {
        BM_LOG_ERROR("cust kernel so missing, path: " << hostSo);
        return BM_FILE_NOT_ACCESS;
    }
    soSize = static_cast<uint64_t>(st.st_size); // 设备侧完整性校验用
    const std::string custJson = dir + "/" + HYBM_SDMA_ORCH_CUST_JSON;
    char resolved[PATH_MAX] = {0};
    if (realpath(custJson.c_str(), resolved) == nullptr || access(resolved, R_OK) != 0) {
        BM_LOG_ERROR("cust json not accessible, path: " << custJson);
        return BM_FILE_NOT_ACCESS;
    }
    // CANN 会复用已迁移的文件；文件生命周期由 CANN 管理，后续初始化保留迁移源。
    aclrtBinaryLoadOption loadOption{};
    loadOption.type = aclrtBinaryLoadOptionType::ACL_RT_BINARY_LOAD_OPT_CPU_KERNEL_MODE;
    loadOption.value.cpuKernelMode = 1; /* mode=1: H2D 迁移通道(CUSTAICPUKernel 专用), 本身不落盘 */
    aclrtBinaryLoadOptions loadOptions{};
    loadOptions.options = &loadOption;
    loadOptions.numOpt = 1;
    aclrtBinHandle bh = nullptr;
    auto ret = VendorApi::Api()->BinaryLoadFromFile(resolved, &loadOptions, &bh);
    if (ret != BM_OK) {
        BM_LOG_ERROR("cust migrate load failed, ret: " << ret << " json: " << resolved);
        return ret;
    }
    aclrtFuncHandle fh = nullptr;
    ret = VendorApi::Api()->BinaryGetFunction(bh, HYBM_SDMA_ORCH_FUNC_NAME, &fh); // GetFunction 才触发设备写文件
    if (ret != BM_OK) {
        /* 返回值不可靠: 实测 CUST 模式下正确入口名也可能 107000 且文件照样落盘,
         * 不作失败处理, 以复制+完整性校验为最终判据 */
        BM_LOG_INFO("cust migrate getfunc ret: " << ret << " (tolerated, verify later)");
    }
    custBinHandle_ = bh; // 保活: 持句柄至进程退出(迁移进程退出才触发清理链, 本进程即用户进程)
    BM_LOG_INFO("cust migrate done, devId: " << devId_ << " soSize: " << soSize);
    return BM_OK;
}

/* 加载 KFC 通道入口: 写临时 json → mode=0 加载 → 取 op "K" 句柄 → 删临时文件
 * (json 须带 .json 扩展名——无扩展名实测加载 107000; mkstemp 模板须以 X 结尾
 * 与扩展名冲突, 故用 pid+计数排它创建; CWD 可能只读, 用 /tmp) */
Result SdmaOrchestrator::LoadKfcChannel(aclrtFuncHandle &fh)
{
    fh = nullptr;
    char path[64] = {0};
    int fd = -1;
    for (uint32_t i = 0; i < 16 && fd < 0; i++) { // 计数上限 16(同名残留/并发冲突防御)
        (void)snprintf(path, sizeof(path), "/tmp/mf_kfc_%d_%u.json", static_cast<int>(getpid()), i);
        fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
    }
    if (fd < 0) {
        BM_LOG_ERROR("kfc tmpfile failed, errno: " << errno);
        return BM_FILE_NOT_ACCESS;
    }
    // 最小 KFC json(functionName=system, kernelSo 指向不存在文件触发 dlsym 回退)
    static constexpr char KFC_JSON_CONTENT[] =
        "{\"K\":{\"opInfo\":{\"opKernelLib\":\"KFCKernel\",\"kernelSo\":\"kfc_min.so\","
        "\"functionName\":\"system\"}}}";
    const ssize_t wantLen = static_cast<ssize_t>(sizeof(KFC_JSON_CONTENT) - 1);
    if (write(fd, KFC_JSON_CONTENT, sizeof(KFC_JSON_CONTENT) - 1) != wantLen) {
        BM_LOG_ERROR("kfc tmpfile write failed, errno: " << errno << " json: " << path);
        (void)close(fd);
        (void)unlink(path);
        return BM_FILE_NOT_ACCESS;
    }
    (void)close(fd);
    aclrtBinHandle bh = nullptr;
    auto ret = LoadCpuKernelBinary(path, bh);
    (void)unlink(path); // json 已消费即删
    if (ret != BM_OK) {
        BM_LOG_ERROR("kfc load failed, ret: " << ret << " json: " << path);
        return ret;
    }
    ret = VendorApi::Api()->BinaryGetFunction(bh, "K", &fh);
    if (ret != BM_OK) {
        BM_LOG_ERROR("kfc getfunc failed, ret: " << ret);
    }
    return ret;
}

Result SdmaOrchestrator::KfcExec(const std::string &cmd)
{
    if (cmd.size() >= HYBM_SDMA_ORCH_CMD_BUF_SIZE) {
        BM_LOG_ERROR("kfc cmd too long, len: " << cmd.size());
        return BM_INVALID_PARAM;
    }
    // 应用流启用遇错即停时，部署命令异常会中止整个 Context。复制和删除分别使用独立 Context。
    void *caller = nullptr;
    auto ret = VendorApi::Api()->GetCurrentContext(&caller);
    if (ret != BM_OK || caller == nullptr) {
        BM_LOG_ERROR("get caller context failed, devId: " << devId_ << " ret: " << ret);
        return BM_ERROR;
    }
    void *deployment = nullptr;
    ret = VendorApi::Api()->CreateContext(&deployment, devId_);
    if (ret != BM_OK) {
        BM_LOG_ERROR("create deployment context failed, devId: " << devId_ << " ret: " << ret);
        return BM_ERROR;
    }
    ret = RunKfcCommand(cmd);
    const auto destroy = VendorApi::Api()->DestroyContext(deployment);
    const auto restore = VendorApi::Api()->SetCurrentContext(caller);
    if (destroy != BM_OK || restore != BM_OK) {
        BM_LOG_ERROR("finish deployment context failed, devId: " << devId_ << " destroy: " << destroy
                                                               << " restore: " << restore << " command: " << ret);
        return BM_ERROR;
    }
    return ret;
}

Result SdmaOrchestrator::RunKfcCommand(const std::string &cmd)
{
    aclrtFuncHandle fh = nullptr;
    auto ret = LoadKfcChannel(fh);
    if (ret != BM_OK) {
        return ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED ? BM_ERROR : ret;
    }
    char buf[HYBM_SDMA_ORCH_CMD_BUF_SIZE] = {0};
    strncpy(buf, cmd.c_str(), sizeof(buf) - 1);
    aclrtLaunchKernelAttr attr{}; // 超时属性: 防设备 shell 挂死卡初始化
    attr.id = aclrtLaunchKernelAttrId::ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
    attr.value.timeout = HYBM_SDMA_ORCH_KFC_TIMEOUT_S;
    aclrtLaunchKernelCfg cfg{};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    void *commandStream = nullptr;
    ret = VendorApi::Api()->CreateStream(&commandStream);
    if (ret != BM_OK) {
        BM_LOG_ERROR("create shell stream failed, ret: " << ret);
        return ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED ? BM_ERROR : ret;
    }
    // 命令串作为 host args 透传 → 设备 OS 内 system() 执行
    ret = VendorApi::Api()->LaunchKernelWithHostArgs(fh, 1, commandStream, &cfg, buf, strlen(buf) + 1, nullptr, 0);
    if (ret != BM_OK) {
        BM_LOG_ERROR("kfc launch failed, ret: " << ret << " cmd: " << cmd);
        (void)VendorApi::Api()->DestroyStream(commandStream);
        return ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED ? BM_ERROR : ret;
    }
    ret = VendorApi::Api()->SynchronizeStream(commandStream);
    if (ret != BM_OK) { // 保留原始错误，507018交由调用方确认实际状态
        if (ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
            BM_LOG_INFO("shell result unconfirmed; postcondition required, sync: " << ret << " cmd: " << cmd);
        } else {
            BM_LOG_ERROR("kfc cmd failed, sync: " << ret << " cmd: " << cmd);
        }
    }
    (void)VendorApi::Api()->DestroyStream(commandStream);
    if (ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
        // shell 同步异常会保留在线程错误记录中，先取走它再执行文件校验。
        const auto last = VendorApi::Api()->GetLastError(0); // ACL_RT_THREAD_LEVEL
        BM_LOG_INFO("shell thread error consumed: " << last);
        if (last != BM_OK && last != HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
            BM_LOG_ERROR("unexpected shell thread error: " << last << " sync: " << ret);
            return BM_ERROR;
        }
    }
    return ret;
}

Result SdmaOrchestrator::CopyToSearchPath(const std::string &deviceSoName, uint64_t soSize)
{
    if (hostPid_ == 0) {
        BM_LOG_ERROR("deployment host pid unavailable, deviceId: " << devId_);
        return BM_INVALID_PARAM;
    }
    // CANN 的迁移目录使用宿主机 PID，容器内 PID 可能属于另一个命名空间。
    const std::string src = "/home/CustAiCpuUser/cust_aicpu_" + std::to_string(dieId_) + "_*_" +
                            std::to_string(hostPid_) + "/" + HYBM_SDMA_ORCH_CUST_SO;
    const std::string dst = std::string(HYBM_SDMA_ORCH_DEV_SEARCH_DIR) + "/" + deviceSoName;
    const std::string copyCmd = "cat " + src + " > " + dst + " && chmod 644 " + dst;
    const auto ret = KfcExec(copyCmd);
    BM_LOG_INFO("deployment copy submitted, devId: " << devId_ << " nonce: " << deployNonce_ << " bytes: " << soSize
                                                     << " shellRet: " << ret);
    return ret;
}

Result SdmaOrchestrator::VerifyDeployment(const std::string &hostSo)
{
    std::ifstream input(hostSo, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad() || bytes.empty()) {
        BM_LOG_ERROR("read deployment source failed, path: " << hostSo);
        return BM_FILE_NOT_ACCESS;
    }
    return CheckDeploymentResult(bytes.data(), bytes.size());
}

Result SdmaOrchestrator::CheckDeploymentResult(const void *bytes, size_t size, bool allowPresent)
{
    void *expected = nullptr;
    auto ret = VendorApi::Api()->Malloc(&expected, size + 128, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != BM_OK) {
        BM_LOG_ERROR("alloc verification buffer failed, ret: " << ret);
        return ret;
    }
    ScopeGuard<void *> release(expected, [](void *p) { (void)VendorApi::Api()->Free(p); });
    if (size != 0) {
        ret = VendorApi::Api()->Memcpy(expected, size, bytes, size, ACL_MEMCPY_HOST_TO_DEVICE);
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("upload verification bytes failed, ret: " << ret);
        return ret;
    }
    HybmSdmaDeployCheck check{};
    check.expectedAddr = reinterpret_cast<uint64_t>(expected);
    check.expectedSize = size;
    check.nonce = deployNonce_;
    check.resultAddr = reinterpret_cast<uint64_t>(expected) + ((size + 63) & ~size_t(63));
    const std::string target = std::string(HYBM_SDMA_ORCH_DEV_SEARCH_DIR) + "/" + deviceSoName_;
    if (target.size() >= sizeof(check.path)) {
        BM_LOG_ERROR("verification path too long, size: " << target.size());
        return BM_INVALID_PARAM;
    }
    memcpy(check.path, target.c_str(), target.size() + 1);
    ret = VendorApi::Api()->Memset(reinterpret_cast<void *>(check.resultAddr), sizeof(HybmSdmaDeployResult), 0,
                                sizeof(HybmSdmaDeployResult));
    aclrtFuncHandle verify = nullptr;
    if (ret == BM_OK) {
        ret = VendorApi::Api()->BinaryGetFunction(binHandle_, "HybmSdmaVerifyDeploy", &verify);
    }
    void *stream = nullptr;
    if (ret == BM_OK) {
        ret = VendorApi::Api()->CreateStream(&stream);
    }
    if (ret != BM_OK) {
        BM_LOG_ERROR("prepare verifier failed, ret: " << ret);
        return ret;
    }
    ScopeGuard<void *> closeStream(stream, [](void *p) { (void)VendorApi::Api()->DestroyStream(p); });
    ret = VendorApi::Api()->LaunchKernelWithHostArgs(verify, 1, stream, nullptr, &check, sizeof(check), nullptr, 0);
    if (ret == BM_OK) {
        ret = VendorApi::Api()->SynchronizeStream(stream);
    }
    HybmSdmaDeployResult result{};
    if (ret == BM_OK) {
        ret = VendorApi::Api()->Memcpy(&result, sizeof(result), reinterpret_cast<void *>(check.resultAddr),
                                       sizeof(result), ACL_MEMCPY_DEVICE_TO_HOST);
    }
    const bool presentAllowed = allowPresent && size == 0 && result.status == 6;
    if (ret != BM_OK || result.nonce != check.nonce || (result.status != 0 && !presentAllowed) ||
        result.compared != size) {
        BM_LOG_ERROR("deployment postcondition failed, ret: " << ret << " status: " << result.status
                                                              << " compared: " << result.compared
                                                              << " expected: " << size << " nonce: " << result.nonce);
        return BM_ERROR;
    }
    const char *message = allowPresent ? "cleanup verifier ready, nonce: "
                          : size       ? "deployed SO byte-for-byte verified, nonce: "
                                       : "deployment files absence verified, nonce: ";
    BM_LOG_INFO(message << check.nonce << " bytes: " << result.compared << " path: " << target);
    return BM_OK;
}

void SdmaOrchestrator::RemoveDeployedKernel()
{
    if (deviceSoOwned_ && launchStream_ != nullptr) {
        const std::string dst = std::string(HYBM_SDMA_ORCH_DEV_SEARCH_DIR) + "/" + deviceSoName_;
        // 首次校验提交失败时，SO 可能尚未真正加载；删除前先执行入口，保留可用的校验代码。
        auto ret = CheckDeploymentResult(nullptr, 0, true);
        if (ret == BM_OK) {
            ret = KfcExec("rm -f " + dst);
        }
        if (ret == BM_OK || ret == HYBM_SDMA_ORCH_KFC_RESULT_UNCONFIRMED) {
            ret = CheckDeploymentResult(nullptr, 0);
        }
        if (ret == BM_OK) {
            BM_LOG_INFO("automatic deploy file removed, devId: " << devId_ << " dst: " << dst);
        } else {
            BM_LOG_ERROR("remove deployed kernel failed, devId: " << devId_ << " dst: " << dst << " ret: " << ret);
        }
    }
    deviceSoOwned_ = false;
    deployNonce_ = 0;
    deviceSoName_.clear();
    hostPid_ = 0;
}

} // namespace mf
} // namespace ock
