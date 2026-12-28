/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * MemFabric_Hybrid is licensed under Mulan PSL v2.
 * You may use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *          http://license.coscl.org.cn/MulanPSL2
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*
 * 07 实机端到端验收: 310P 单卡双 die(dev0/dev1) 2-rank HBM/DRAM 分池和单实体双池验证
 * 每个进程只创建并 Join 一个实体，分别验证 HBM 的 H2G/G2H/G2G 和 DRAM 的 H2GH/GH2H。
 * 用法: ./07_310p_die_pair_pool <hbm|dram|dual> <0|1>
 */
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <unistd.h>
#include "smem.h"
#include "smem_bm.h"

#define STORE_URL "tcp://127.0.0.1:8576"
#define HBM_POOL_SIZE (32UL * 1024UL * 1024UL)
#define DRAM_POOL_SIZE (16UL * 1024UL * 1024UL)
#define TEST_LEN (8UL * 1024UL * 1024UL)
#define WORK_DIR_HBM "/tmp/p5_e2e_hbm"
#define WORK_DIR_DRAM "/tmp/p5_e2e_dram"
#define TAG_HBM 0x5A5AA5A500000000ULL
#define TAG_DRAM 0xA55A5AA500000000ULL

static int g_rank = -1;
static const char *g_workDir = nullptr;

static void Step(const char *name, int32_t ret)
{
    if (ret != 0) {
        printf("[r%d FAIL] %-36s ret=%d\n", g_rank, name, ret);
        exit(1);
    }
    printf("[r%d OK]   %-36s\n", g_rank, name);
}

static void WriteDone(const char *name)
{
    char path[128];
    (void)snprintf(path, sizeof(path), "%s/%s%d", g_workDir, name, g_rank);
    FILE *fp = fopen(path, "w");
    if (fp != nullptr) {
        (void)fprintf(fp, "1\n");
        (void)fclose(fp);
    }
}

static void WaitPeerDone(const char *name)
{
    char path[128];
    (void)snprintf(path, sizeof(path), "%s/%s%d", g_workDir, name, 1 - g_rank);
    for (int i = 0; i < 30000; i++) {
        if (access(path, F_OK) == 0) {
            return;
        }
        usleep(1000);
    }
    printf("[r%d FAIL] wait %s timeout\n", g_rank, name);
    exit(1);
}

static void PrepareWorkDir(void)
{
    const char *marker = "/dir_ready";
    char markerPath[128];
    (void)snprintf(markerPath, sizeof(markerPath), "%s%s", g_workDir, marker);
    if (g_rank == 0) {
        (void)system((std::string("rm -rf ") + g_workDir + " && mkdir -p " + g_workDir).c_str());
        FILE *fp = fopen(markerPath, "w");
        if (fp != nullptr) {
            (void)fprintf(fp, "%d\n", static_cast<int>(getpid()));
            (void)fclose(fp);
        }
        return;
    }
    char oldContent[32] = {0};
    FILE *fp = fopen(markerPath, "r");
    if (fp != nullptr) {
        (void)fgets(oldContent, sizeof(oldContent), fp);
        (void)fclose(fp);
    }
    bool hadMarker = oldContent[0] != '\0';
    char content[32] = {0};
    for (int i = 0; i < 30000; i++) {
        FILE *cur = fopen(markerPath, "r");
        bool exists = cur != nullptr;
        if (exists) {
            content[0] = '\0';
            (void)fgets(content, sizeof(content), cur);
            (void)fclose(cur);
        }
        if ((!hadMarker && exists) || (hadMarker && (!exists || strcmp(content, oldContent) != 0))) {
            return;
        }
        usleep(1000);
    }
    printf("[r1 FAIL] wait workdir ready timeout\n");
    exit(1);
}

static uint64_t CheckPattern(const uint64_t *actual, uint64_t tag, int sourceRank)
{
    uint64_t mismatch = 0;
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        if (actual[i] != tag + static_cast<uint64_t>(sourceRank) * 0x10000ULL + i) {
            mismatch++;
        }
    }
    return mismatch;
}

static smem_bm_t CreateAndJoinPool(bool hbm, bool dual, void **own, void **peer)
{
    smem_bm_create_option_t option{};
    option.dataOpType = hbm ? SMEMB_DATA_OP_SDMA : SMEMB_DATA_OP_HOST_SHM;
    if (hbm) {
        option.maxHbmSize = HBM_POOL_SIZE;
        option.localHBMSize = HBM_POOL_SIZE;
    }
    if (!hbm || dual) {
        option.maxDramSize = DRAM_POOL_SIZE;
        option.localDRAMSize = DRAM_POOL_SIZE;
    }
    smem_bm_t pool = smem_bm_create2(hbm ? 0 : 1, &option);
    if (pool == nullptr) {
        printf("[r%d FAIL] smem_bm_create2(%s)\n", g_rank, hbm ? "HBM" : "DRAM");
        return nullptr;
    }
    Step(hbm ? "smem_bm_create2(HBM)" : "smem_bm_create2(DRAM)", 0);
    Step(hbm ? "smem_bm_join(HBM)" : "smem_bm_join(DRAM)", smem_bm_join(pool, 0));
    auto memType = hbm ? SMEM_MEM_TYPE_DEVICE : SMEM_MEM_TYPE_HOST;
    *own = smem_bm_ptr_by_mem_type(pool, memType, static_cast<uint16_t>(g_rank));
    *peer = smem_bm_ptr_by_mem_type(pool, memType, static_cast<uint16_t>(1 - g_rank));
    printf("[r%d INFO] %s own=%p peer=%p\n", g_rank, hbm ? "HBM" : "DRAM", *own, *peer);
    if (*own == nullptr || *peer == nullptr) {
        printf("[r%d FAIL] %s gva null\n", g_rank, hbm ? "HBM" : "DRAM");
        return nullptr;
    }
    WriteDone("poolJoined");
    WaitPeerDone("poolJoined");
    return pool;
}

static void RunHbmPhaseA(smem_bm_t pool, void *own, void *peer)
{
    auto *host = static_cast<uint64_t *>(malloc(TEST_LEN));
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        host[i] = TAG_HBM + static_cast<uint64_t>(g_rank) * 0x10000ULL + i;
    }
    smem_copy_params_t params{host, peer, TEST_LEN, nullptr};
    Step("H2G write peer HBM", smem_bm_copy(pool, &params, SMEMB_COPY_H2G, 0));
    WriteDone("hbmA");
    WaitPeerDone("hbmA");
    params.src = own;
    params.dest = host;
    Step("G2H read own HBM", smem_bm_copy(pool, &params, SMEMB_COPY_G2H, 0));
    auto mismatch = CheckPattern(host, TAG_HBM, 1 - g_rank);
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mismatch == 0 ? "OK" : "FAIL", "PhaseA cross H2G/G2H",
           static_cast<unsigned long long>(mismatch));
    free(host);
    if (mismatch != 0) {
        exit(1);
    }
}

static void RunHbmPhaseB(smem_bm_t pool, void *own, void *peer)
{
    auto *host = static_cast<uint64_t *>(malloc(TEST_LEN));
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        host[i] = TAG_HBM + 0x555500000000ULL + static_cast<uint64_t>(g_rank) * 0x10000ULL + i;
    }
    smem_copy_params_t params{host, own, TEST_LEN, nullptr};
    Step("H2G write own HBM", smem_bm_copy(pool, &params, SMEMB_COPY_H2G, 0));
    WriteDone("hbmB");
    WaitPeerDone("hbmB");
    void *tail = static_cast<char *>(own) + TEST_LEN;
    params.src = peer;
    params.dest = tail;
    Step("G2G peer->own(tail)", smem_bm_copy(pool, &params, SMEMB_COPY_G2G, ASYNC_COPY_FLAG));
    Step("wait for G2G", smem_bm_wait(pool));
    params.src = tail;
    params.dest = host;
    Step("G2H read own tail", smem_bm_copy(pool, &params, SMEMB_COPY_G2H, 0));
    auto mismatch = CheckPattern(host, TAG_HBM + 0x555500000000ULL, 1 - g_rank);
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mismatch == 0 ? "OK" : "FAIL", "PhaseB G2G cross-die",
           static_cast<unsigned long long>(mismatch));
    free(host);
    if (mismatch != 0) {
        exit(1);
    }
}

static void RunDramPhase(smem_bm_t pool, void *own, void *peer)
{
    auto *host = static_cast<uint64_t *>(malloc(TEST_LEN));
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        host[i] = TAG_DRAM + static_cast<uint64_t>(g_rank) * 0x10000ULL + i;
    }
    smem_copy_params_t params{host, peer, TEST_LEN, nullptr};
    Step("H2GH write peer DRAM", smem_bm_copy(pool, &params, SMEMB_COPY_H2GH, 0));
    WriteDone("dramC");
    WaitPeerDone("dramC");
    params.src = own;
    params.dest = host;
    Step("GH2H read own DRAM", smem_bm_copy(pool, &params, SMEMB_COPY_G2H, 0));
    auto mismatch = CheckPattern(host, TAG_DRAM, 1 - g_rank);
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mismatch == 0 ? "OK" : "FAIL", "PhaseC DRAM H2GH/GH2H",
           static_cast<unsigned long long>(mismatch));
    free(host);
    if (mismatch != 0) {
        exit(1);
    }
}

static void RunDualPhase(smem_bm_t pool, void *ownHbm)
{
    auto *own = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_HOST, static_cast<uint16_t>(g_rank));
    auto *peer = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_HOST, static_cast<uint16_t>(1 - g_rank));
    if (!own || !peer) {
        exit(1);
    }
    RunDramPhase(pool, own, peer);
    auto *device = static_cast<char *>(ownHbm) + 2 * TEST_LEN;
    auto *host = static_cast<char *>(peer);
    void *sources[] = {host, host + TEST_LEN / 2};
    void *destinations[] = {device, device + TEST_LEN / 2};
    uint64_t sizes[] = {TEST_LEN / 2, TEST_LEN / 2};
    smem_batch_copy_params_t batch{sources, destinations, sizes, 2, nullptr};
    Step("peer DRAM to own HBM", smem_bm_copy_batch(pool, &batch, SMEMB_COPY_G2G, 0));
    smem_copy_params_t copy{device, host + TEST_LEN, TEST_LEN, nullptr};
    Step("own HBM to peer DRAM", smem_bm_copy(pool, &copy, SMEMB_COPY_G2G, 0));
    auto *data = static_cast<uint64_t *>(calloc(1, TEST_LEN));
    if (!data) {
        exit(1);
    }
    smem_copy_params_t read{host + TEST_LEN, data, TEST_LEN, nullptr};
    Step("read peer DRAM", smem_bm_copy(pool, &read, SMEMB_COPY_GH2H, 0));
    auto mismatch = CheckPattern(data, TAG_DRAM, g_rank);
    free(data);
    printf("[r%d] PhaseD DRAM -> HBM -> DRAM mismatch=%llu\n", g_rank, static_cast<unsigned long long>(mismatch));
    if (mismatch != 0) {
        exit(1);
    }
}

int main(int argc, char *argv[])
{
    if (argc != 3 ||
        (strcmp(argv[1], "hbm") != 0 && strcmp(argv[1], "dram") != 0 && strcmp(argv[1], "dual") != 0) ||
        (strcmp(argv[2], "0") != 0 && strcmp(argv[2], "1") != 0)) {
        printf("usage: %s <hbm|dram|dual> <0|1>\n", argv[0]);
        return 1;
    }
    const bool dual = strcmp(argv[1], "dual") == 0;
    const bool hbm = dual || strcmp(argv[1], "hbm") == 0;
    g_rank = atoi(argv[2]);
    g_workDir = getenv("MF_07_WORK_DIR");
    if (g_workDir == nullptr) {
        g_workDir = hbm ? WORK_DIR_HBM : WORK_DIR_DRAM;
        PrepareWorkDir();
    }

    Step("smem_init", smem_init(0));
    smem_bm_config_t cfg;
    Step("smem_bm_config_init", smem_bm_config_init(&cfg));
    cfg.autoRanking = false;
    cfg.rankId = static_cast<uint32_t>(g_rank);
    cfg.startConfigStoreServer = (g_rank == 0);
    Step("smem_bm_init", smem_bm_init(STORE_URL, 2, static_cast<uint16_t>(g_rank), &cfg));

    void *own = nullptr;
    void *peer = nullptr;
    smem_bm_t pool = CreateAndJoinPool(hbm, dual, &own, &peer);
    if (pool == nullptr) {
        return 1;
    }
    if (hbm) {
        RunHbmPhaseA(pool, own, peer);
        RunHbmPhaseB(pool, own, peer);
        if (dual) {
            RunDualPhase(pool, own);
        }
    } else {
        RunDramPhase(pool, own, peer);
    }

    WriteDone("finished");
    WaitPeerDone("finished");
    smem_bm_destroy(pool);
    Step(hbm ? "smem_bm_destroy(HBM)" : "smem_bm_destroy(DRAM)", 0);
    smem_bm_uninit(0);
    Step("smem_bm_uninit", 0);
    printf("=== P5 r%d DONE ===\n", g_rank);
    return 0;
}
