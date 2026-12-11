#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# MemFabric_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

set -ex

if [ -n "$RELEASE_TAG" ]; then
    version=$(python3 .gitcode/workflows/scripts/wheel_version.py "$RELEASE_TAG")
    echo "$version" > VERSION
else
    build_date=$(date +%Y%m%d)
    if [ "$CI_EVENT" = Manual ]; then
        build_date="$NIGHTLY_BUILD_DATE"
        if [[ ! "$build_date" =~ ^[0-9]{8}$ ]]; then
            echo 'Error: build_date must contain eight digits in YYYYMMDD format' >&2
            exit 1
        fi
    fi
    base_version=$(cat VERSION)
    version="$base_version.dev$build_date"
fi

build_wheel() {
    bash script/build_and_pack_run.sh \
        --build_test ON \
        --build_hcom ON \
        --build_etcd_backend ON \
        "$@"
}

wheel_dir="${PWD}/BeiMing_output"
mkdir -p "${wheel_dir}"

for python_abi in cp310-cp310 cp311-cp311 cp312-cp312 cp313-cp313; do
    (
        export PYTHON_HOME="/opt/python/${python_abi}"
        export PATH="${PYTHON_HOME}/bin:/usr/bin:${PATH}"

        python3 -m pip install --upgrade pip
        python3 -m pip install --upgrade setuptools wheel pybind11==3.0.1
        python3 -m pip install --force-reinstall auditwheel
        python3 --version

        for distribution in memfabric_hybrid memfabric_hybrid_cpu; do
            xpu_type=NPU
            if [ "${distribution}" = memfabric_hybrid_cpu ]; then
                xpu_type=NONE
            fi

            if [ -n "$RELEASE_TAG" ]; then
                build_wheel --xpu_type "$xpu_type" --build_python_whl_type release
            else
                build_wheel --xpu_type "$xpu_type" --build_python_whl_type daily --build_date "$build_date"
            fi

            cp output/memfabric_hybrid/wheel/"${distribution}-${version}-${python_abi}-"*.whl "${wheel_dir}/"
        done

        smoke_dir=$(mktemp -d)
        trap 'rm -rf "${smoke_dir}"' EXIT
        python3 -m venv "${smoke_dir}"
        "${smoke_dir}/bin/python" -m pip install --no-index --find-links "${wheel_dir}" \
            "memfabric_hybrid_cpu==${version}"
        "${smoke_dir}/bin/python" -I -c "import memfabric_hybrid"
    )
done
