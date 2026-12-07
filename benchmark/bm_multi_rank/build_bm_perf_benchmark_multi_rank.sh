#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
BM_MULTI_RANK_EXAMPLE_DIR=$(dirname $(readlink -f "$0"))
PROJ_DIR=${BM_MULTI_RANK_EXAMPLE_DIR}/../../../

cd ${BM_MULTI_RANK_EXAMPLE_DIR}
mkdir build
cmake . -B build
make -C build
mkdir ${PROJ_DIR}/output/bm_perf_benchmark_multi_rank -p
cp -rf ${BM_MULTI_RANK_EXAMPLE_DIR}/bm_perf_benchmark_multi_rank ${PROJ_DIR}/output/bm_perf_benchmark_multi_rank/

rm -rf ${BM_MULTI_RANK_EXAMPLE_DIR}/bm_perf_benchmark_multi_rank
rm -rf ${BM_MULTI_RANK_EXAMPLE_DIR}/build
