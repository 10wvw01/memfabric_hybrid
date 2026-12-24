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

/*
 * P5 实机端到端验收: 310P 单卡双 die(dev0/dev1) 2-rank BM 双池
 * HBM 池(SDMA 位 -> HybmVmmBasedSegment HAL 内存 + HostDataOpSDMA) +
 * DRAM 池(HOST_SHM -> HybmHostShmSegment)
 * 校验流: HBM 池 H2G(peer) -> G2H(own) 读回; G2G peer->own 读回; DRAM 池 H2GH/GH2H 和异构 G2G 往返
 * 用法: ./p5_e2e 0 &  ./p5_e2e 1 &  wait
 */
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>
#include <unistd.h>
#include "smem.h"
#include "smem_bm.h"

#define STORE_URL "tcp://127.0.0.1:8576"
#define HBM_POOL_SIZE (32UL * 1024UL * 1024UL)
#define DRAM_POOL_SIZE (32UL * 1024UL * 1024UL)
#define TEST_LEN (8UL * 1024UL * 1024UL)
#define WORK_DIR "/tmp/p5_e2e"
#define TAG_HBM 0x5A5AA5A500000000ULL
#define TAG_DRAM 0xA55A5AA500000000ULL

static int g_rank = -1;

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
    (void)snprintf(path, sizeof(path), "%s/%s%d", WORK_DIR, name, g_rank);
    FILE *fp = fopen(path, "w");
    if (fp != nullptr) {
        (void)fprintf(fp, "1\n");
        (void)fclose(fp);
    }
}

static void WaitPeerDone(const char *name)
{
    char path[128];
    (void)snprintf(path, sizeof(path), "%s/%s%d", WORK_DIR, name, 1 - g_rank);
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
    const char *marker = WORK_DIR "/dir_ready";
    if (g_rank == 0) {
        /* 仅 rank0 清理/建目录, 消除双进程 rm -rf 与 mkdir 的竞态; 标记写入 PID,
         * rank1 以内容区分"上一轮旧标记"与"本轮新标记"(rank0 先行场景免白等) */
        (void)system("rm -rf " WORK_DIR " && mkdir -p " WORK_DIR);
        FILE *fp = fopen(marker, "w");
        if (fp != nullptr) {
            (void)fprintf(fp, "%d\n", static_cast<int>(getpid()));
            (void)fclose(fp);
        }
        return;
    }
    /* rank1: 先等旧标记消失或内容变化(rank0 已开始新一轮清理), 再等新标记出现 */
    char oldContent[32] = {0};
    FILE *fp = fopen(marker, "r");
    if (fp != nullptr) {
        (void)fgets(oldContent, sizeof(oldContent), fp);
        (void)fclose(fp);
    }
    bool hadMarker = oldContent[0] != '\0';
    char content[32] = {0};
    for (int i = 0; i < 30000; i++) {
        FILE *cur = fopen(marker, "r");
        bool exists = cur != nullptr;
        if (exists) {
            content[0] = '\0';
            (void)fgets(content, sizeof(content), cur);
            (void)fclose(cur);
        }
        /* 无旧标记: 等出现即可; 有旧标记: 等它消失或变成不同 PID(内容变化即新一轮) */
        if ((!hadMarker && exists) || (hadMarker && (!exists || strcmp(content, oldContent) != 0))) {
            return;
        }
        usleep(1000);
    }
    printf("[r1 FAIL] wait workdir ready timeout\n");
    exit(1);
}

// 两个方向使用不同的目标区，避免第一个方向失败后误读旧数据。
static void VerifyMixedCopies(smem_bm_t pool, void *ownHbm, void *peerDram, uint64_t *readback)
{
    auto *device = static_cast<char *>(ownHbm) + 2 * TEST_LEN;
    auto *host = static_cast<char *>(peerDram) + TEST_LEN;
    smem_copy_params_t toDevice{peerDram, device, TEST_LEN, nullptr};
    smem_copy_params_t toHost{device, host, TEST_LEN, nullptr};
    Step("G2G peer DRAM to own HBM", smem_bm_copy(pool, &toDevice, SMEMB_COPY_G2G, 0));
    Step("G2G own HBM to peer DRAM", smem_bm_copy(pool, &toHost, SMEMB_COPY_G2G, 0));
    memset(readback, 0, TEST_LEN);
    smem_copy_params_t read{host, readback, TEST_LEN, nullptr};
    Step("GH2H read peer DRAM", smem_bm_copy(pool, &read, SMEMB_COPY_GH2H, 0));

    // 阶段 C 写入对端 DRAM 的数据来自本 rank。
    uint64_t mismatch = 0;
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); ++i) {
        if (readback[i] != TAG_DRAM + static_cast<uint64_t>(g_rank) * 0x10000ULL + i) {
            ++mismatch;
        }
    }
    printf("[r%d %s] PhaseD DRAM -> HBM -> DRAM mismatch=%llu\n", g_rank, mismatch == 0 ? "OK" : "FAIL",
           static_cast<unsigned long long>(mismatch));
    if (mismatch != 0) {
        exit(1);
    }
}

int main(int argc, char *argv[])
{
    if (argc != 2 || (strcmp(argv[1], "0") != 0 && strcmp(argv[1], "1") != 0)) {
        printf("usage: %s <0|1>\n", argv[0]);
        return 1;
    }
    g_rank = atoi(argv[1]);
    PrepareWorkDir(); /* rank0 建目录并放标记, rank1 等标记就绪(代替固定 usleep) */

    Step("smem_init", smem_init(0));
    smem_bm_config_t cfg;
    Step("smem_bm_config_init", smem_bm_config_init(&cfg));
    cfg.autoRanking = false;
    cfg.rankId = static_cast<uint32_t>(g_rank);
    cfg.startConfigStoreServer = (g_rank == 0);
    Step("smem_bm_init", smem_bm_init(STORE_URL, 2, static_cast<uint16_t>(g_rank), &cfg));

    // 同一 rank 只入组一次，通过内存类型选择同一实体的 HBM 或 DRAM 段。
    smem_bm_create_option_t opt{};
    opt.maxHbmSize = HBM_POOL_SIZE;
    opt.localHBMSize = HBM_POOL_SIZE;
    opt.maxDramSize = DRAM_POOL_SIZE;
    opt.localDRAMSize = DRAM_POOL_SIZE;
    opt.dataOpType = SMEMB_DATA_OP_SDMA;
    smem_bm_t pool = smem_bm_create2(0, &opt);
    if (pool == nullptr) {
        printf("[r%d FAIL] smem_bm_create2(HBM+DRAM)\n", g_rank);
        return 1;
    }
    Step("smem_bm_join(HBM+DRAM)", smem_bm_join(pool, 0));

    // 先入组的 rank 需要等待对端加入，才能访问两个段的对端映射。
    WriteDone("joined");
    WaitPeerDone("joined");

    void *ownHbm = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_DEVICE, static_cast<uint16_t>(g_rank));
    void *peerHbm = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_DEVICE, static_cast<uint16_t>(1 - g_rank));
    printf("[r%d INFO] HBM own=%p peer=%p\n", g_rank, ownHbm, peerHbm);
    if (ownHbm == nullptr || peerHbm == nullptr) {
        printf("[r%d FAIL] HBM gva null\n", g_rank);
        return 1;
    }

    void *peerDram = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_HOST, static_cast<uint16_t>(1 - g_rank));
    void *ownDram = smem_bm_ptr_by_mem_type(pool, SMEM_MEM_TYPE_HOST, static_cast<uint16_t>(g_rank));
    printf("[r%d INFO] DRAM own=%p peer=%p\n", g_rank, ownDram, peerDram);
    if (ownDram == nullptr || peerDram == nullptr) {
        printf("[r%d FAIL] DRAM gva null\n", g_rank);
        return 1;
    }

    /* ---- 校验 Phase A: HBM 池 H2G 写 peer -> 对端 G2H 读回校验 ---- */
    uint64_t *hostSrc = static_cast<uint64_t *>(malloc(TEST_LEN));
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        hostSrc[i] = TAG_HBM + (uint64_t)g_rank * 0x10000ULL + i;
    }
    smem_copy_params_t p{};
    p.src = hostSrc;
    p.dest = peerHbm;
    p.dataSize = TEST_LEN;
    p.stream = nullptr;
    Step("H2G write peer HBM", smem_bm_copy(pool, &p, SMEMB_COPY_H2G, 0));
    WriteDone("hbmA");
    WaitPeerDone("hbmA");
    /* 对端已写我的 HBM, 从 own GVA 读回校验 */
    p.src = ownHbm;
    p.dest = hostSrc;
    Step("G2H read own HBM", smem_bm_copy(pool, &p, SMEMB_COPY_G2H, 0));
    uint64_t mm = 0;
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        if (hostSrc[i] != TAG_HBM + (uint64_t)(1 - g_rank) * 0x10000ULL + i) {
            mm++;
        }
    }
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mm == 0 ? "OK" : "FAIL", "PhaseA cross H2G/G2H",
           (unsigned long long)mm);
    if (mm != 0) {
        return 1;
    }

    /* ---- 校验 Phase B: HBM 池 G2G(peer前段 -> own后段, 与 pattern 区分离避免交叉覆写) ---- */
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        hostSrc[i] = TAG_HBM + 0x555500000000ULL + (uint64_t)g_rank * 0x10000ULL + i;
    }
    p.src = hostSrc;
    p.dest = ownHbm; /* pattern 写 own 前段 */
    Step("H2G write own HBM", smem_bm_copy(pool, &p, SMEMB_COPY_H2G, 0));
    WriteDone("hbmB");
    WaitPeerDone("hbmB");

    void *g2gDst = static_cast<char *>(ownHbm) + TEST_LEN; /* own 后段作 G2G 目的 */
    p.src = peerHbm;
    p.dest = g2gDst;
    Step("G2G peer->own(tail)", smem_bm_copy(pool, &p, SMEMB_COPY_G2G, 0));
    p.src = g2gDst;
    p.dest = hostSrc;
    Step("G2H read own tail", smem_bm_copy(pool, &p, SMEMB_COPY_G2H, 0));
    mm = 0;
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        if (hostSrc[i] != TAG_HBM + 0x555500000000ULL + (uint64_t)(1 - g_rank) * 0x10000ULL + i) {
            mm++;
        }
    }
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mm == 0 ? "OK" : "FAIL", "PhaseB G2G cross-die",
           (unsigned long long)mm);
    if (mm != 0) {
        return 1;
    }

    /* ---- 校验 Phase C: DRAM 池 H2GH 写 peer -> GH2H 读回 own ---- */
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        hostSrc[i] = TAG_DRAM + (uint64_t)g_rank * 0x10000ULL + i;
    }
    p.src = hostSrc;
    p.dest = peerDram;
    Step("H2GH write peer DRAM", smem_bm_copy(pool, &p, SMEMB_COPY_H2GH, 0));
    WriteDone("dramC");
    WaitPeerDone("dramC");
    p.src = ownDram;
    p.dest = hostSrc;
    Step("GH2H read own DRAM", smem_bm_copy(pool, &p, SMEMB_COPY_GH2H, 0));
    mm = 0;
    for (uint64_t i = 0; i < TEST_LEN / sizeof(uint64_t); i++) {
        if (hostSrc[i] != TAG_DRAM + (uint64_t)(1 - g_rank) * 0x10000ULL + i) {
            mm++;
        }
    }
    printf("[r%d %s] %-36s mismatch=%llu\n", g_rank, mm == 0 ? "OK" : "FAIL", "PhaseC DRAM H2GH/GH2H",
           (unsigned long long)mm);
    if (mm != 0) {
        return 1;
    }
    VerifyMixedCopies(pool, ownHbm, peerDram, hostSrc);
    free(hostSrc);

    // 两个 rank 都完成读回后再释放共享映射。
    WriteDone("verified");
    WaitPeerDone("verified");
    smem_bm_destroy(pool);
    smem_bm_uninit(0);
    Step("smem_bm_uninit", 0);
    printf("=== P5 r%d DONE ===\n", g_rank);
    return 0;
}
