# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# The official image source is quay.io/ascend/vllm-ascend,
# and the configuration uses domestic Chinese mirrors to speed up downloads.
# This image supports a2. If you use it on other models,
# you'll need to replace it with the corresponding image.
# eg a3: quay.nju.edu.cn/ascend/vllm-ascend:v0.20.2rc1-a3
FROM quay.nju.edu.cn/ascend/vllm-ascend:v0.20.2rc1

LABEL maintainer="MemFabric Team"
LABEL description="MemFabric development container (Ascend NPU)"
LABEL version="1.0.0"


RUN apt-get update && apt-get install -y --no-install-recommends \
    doxygen \
    graphviz \
    gdb \
    valgrind \
    strace \
    ltrace \
    cgdb \
    dos2unix \
    bc \
    lcov \
    pciutils \
    && rm -rf /var/lib/apt/lists/*

RUN echo "=== Toolchain versions ===" \
    && gcc --version | head -1 \
    && cmake --version | head -1 \
    && ninja --version \
    && python3 --version \
    && gdb --version | head -1 \
    && valgrind --version

RUN mkdir -p /etc/pip && \
    echo "[global]" > /etc/pip.conf && \
    echo "index-url = https://mirrors.aliyun.com/pypi/simple/" >> /etc/pip.conf && \
    echo "trusted-host = mirrors.aliyun.com" >> /etc/pip.conf

WORKDIR /workspaces/memcache
