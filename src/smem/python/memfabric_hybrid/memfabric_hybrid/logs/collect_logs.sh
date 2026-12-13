#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
# MemCache_Hybrid is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

# =============================================================================
# collect_logs.sh - One-click log collection for troubleshooting
# =============================================================================
# Collects environment info and runtime logs into a single tar.gz archive:
#   1. Environment: kernel/OS/HDK/CANN/memcache/memfabric/vLLM/vLLM Ascend/SGLang versions
#   2. Logs:
#      - ptracer/telemetry: /var/log/memfabric_hybrid/
#      - MemCache:          /var/log/memcache_hybrid/ (including ptrace/)
#      - Ascend logs:       plog and device logs for recent ptracer PIDs
#      - kernel ring buf:   dmesg
#
# Usage:
#   bash collect_logs.sh                              # collect defaults, output to current dir
#   bash collect_logs.sh --output-dir=/data/logs      # specify output directory
#   bash collect_logs.sh --no-plog                    # skip Ascend logs (can be large)
#   bash collect_logs.sh --hours=6                    # collect logs modified in the latest 6 hours
#   bash collect_logs.sh --no-dmesg                   # skip dmesg
#   bash collect_logs.sh --max-size=4096              # selected log size limit per source in MB
#
# NOTE: Some log paths (Ascend logs, dmesg) may require root privileges to read.
#       Review the archive for sensitive data (paths, hostnames) before sharing.
# =============================================================================

set -uo pipefail

# ---- Constants --------------------------------------------------------------
readonly SCRIPT_NAME="$(basename "$0")"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
readonly DEFAULT_OUTPUT_DIR="."

# Log source directories (issue #228).
readonly MEMFABRIC_LOG_DIR="/var/log/memfabric_hybrid"
readonly MEMCACHE_LOG_DIR="/var/log/memcache_hybrid"
readonly DEFAULT_ASCEND_LOG_DIR="/root/ascend/log"

# Version / environment info file locations.
readonly MEMCACHE_INSTALL_DIR="/usr/local/memcache_hybrid"
readonly HCCL_ROOTINFO_FILE="/etc/hccl_rootinfo.json"
readonly ASCEND_DRIVER_INFO="/usr/local/Ascend/driver/version.info"
readonly ASCEND_INSTALL_INFO="/etc/ascend_install.info"
readonly ASCEND_TOOLKIT_DIR="/usr/local/Ascend/ascend-toolkit/latest"

# Default selected log size limit per source (MB).
readonly DEFAULT_MAX_SIZE_MB=2048
readonly DEFAULT_LOG_HOURS=6

# Archive top-level folder name.
readonly ARCHIVE_PREFIX="memfabric_log"

# ---- Options (mutable) -----------------------------------------------------
OUTPUT_DIR="${DEFAULT_OUTPUT_DIR}"
COLLECT_PLOG="y"
COLLECT_DMESG="y"
MAX_SIZE_MB="${DEFAULT_MAX_SIZE_MB}"
ASCEND_LOG_DIR="${ASCEND_PROCESS_LOG_PATH:-$DEFAULT_ASCEND_LOG_DIR}"
LOG_HOURS="${DEFAULT_LOG_HOURS}"

# ---- Helpers ---------------------------------------------------------------
print_info()  { echo "[INFO]  $*"; }
print_warn()  { echo -e "\e[33m[WARN]\e[0m  $*"; }
print_error() { echo -e "\e[31m[ERROR]\e[0m $*"; }
print_ok()    { echo -e "\e[32m[OK]\e[0m    $*"; }

print_help() {
    cat <<EOF
Usage: bash ${SCRIPT_NAME} [OPTIONS]

One-click collection of MemCache environment info and logs for troubleshooting.

Options:
  --output-dir=<dir>   Output directory for the tar.gz archive (default: current dir)
  --no-plog            Skip Ascend log collection (useful when logs are huge)
  --hours=<N>          Look back N hours for logs and active ptracer PIDs (default: ${DEFAULT_LOG_HOURS})
  --no-dmesg           Skip kernel dmesg collection
  --max-size=<MB>      Max selected size per log source in MB (default: ${DEFAULT_MAX_SIZE_MB})
  --help, -h           Show this help message

Collected items:
  Environment:
    - kernel version, OS version
    - HDK/driver version, CANN version
    - memcache, memfabric, vLLM, vLLM Ascend, SGLang versions
    - NPU device info, running processes, disk/memory usage
  Logs:
    - ptracer/telemetry:  ${MEMFABRIC_LOG_DIR}/
    - MemCache logs:      ${MEMCACHE_LOG_DIR}/
    - ptracer PID sources: ${MEMFABRIC_LOG_DIR}/ and ${MEMCACHE_LOG_DIR}/ptrace/
    - Ascend logs:        all plog and device logs for PIDs from recent ptracer_<pid>.dat files
                          under ASCEND_PROCESS_LOG_PATH (default: ${DEFAULT_ASCEND_LOG_DIR}/)
    - kernel ring buffer:  dmesg

Output:
  <output-dir>/${ARCHIVE_PREFIX}_${TIMESTAMP}/
  <output-dir>/${ARCHIVE_PREFIX}_${TIMESTAMP}.tar.gz
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --output-dir=*)
            OUTPUT_DIR="${1#*=}"
            shift
            ;;
        --no-plog)
            COLLECT_PLOG="n"
            shift
            ;;
        --hours=*)
            local val="${1#*=}"
            if ! [[ "$val" =~ ^[0-9]+$ ]] || [[ "$val" -le 0 ]]; then
                print_error "invalid --hours value: '$val', must be a positive integer"
                exit 1
            fi
            LOG_HOURS="$val"
            shift
            ;;
        --no-dmesg)
            COLLECT_DMESG="n"
            shift
            ;;
        --max-size=*)
            local val="${1#*=}"
            if ! [[ "$val" =~ ^[0-9]+$ ]] || [[ "$val" -le 0 ]]; then
                print_error "invalid --max-size value: '$val', must be a positive integer"
                exit 1
            fi
            MAX_SIZE_MB="$val"
            shift
            ;;
        --help|-h)
            print_help
            exit 0
            ;;
        *)
            print_error "unknown option: $1"
            print_help
            exit 1
            ;;
        esac
    done
}

# Echo a command's stdout+stderr, swallowing non-zero exit status.
# Usage: run_or_skip "description" command [args...]
run_or_skip() {
    local desc="$1"; shift
    local out
    if out=$("$@" 2>&1); then
        echo "$out"
    else
        echo "$desc: command failed or not available"
    fi
}

# Print version info for a Python package by reading the VERSION file
# from site-packages. Falls back to pip3 show if the package or VERSION
# file is not found.
# Usage: print_pkg_version <package_name>
print_pkg_version() {
    local pkg="$1"
    local pkg_dir
    pkg_dir=$(python3 -c "import ${pkg}, os; print(os.path.dirname(${pkg}.__file__))" 2>/dev/null)
    if [[ -n "$pkg_dir" && -f "${pkg_dir}/VERSION" ]]; then
        echo "[site-packages: ${pkg_dir}/VERSION]"
        cat "${pkg_dir}/VERSION"
    else
        if [[ -n "$pkg_dir" ]]; then
            echo "VERSION not found in package dir: ${pkg_dir}"
        fi
        echo "[pip3 show ${pkg}]"
        run_or_skip "pip3 show" pip3 show "$pkg" 2>/dev/null
    fi
}

# ---- Environment info collection -------------------------------------------
print_env_section() {
    printf '\n%s\n%s\n' "$1" '----------------------------------------------------------------------------'
}

print_version_row() {
    awk -v name="$1" -F '[[:space:]]*[:=][[:space:]]*' '
        tolower($1) ~ /^(mf |memcache_hybrid )?version$/ {version = $2}
        $1 == "git" && $2 ~ /^[[:xdigit:]]+$/ {commit = substr($2, 1, 12)}
        END {
            if (version == "") version = "N/A"
            if (commit != "") printf "  %-18s %-22s git %s\n", name, version, commit
            else printf "  %-18s %s\n", name, version
        }
    ' <<< "$2"
}

read_version_file() {
    printf '[%s]\n' "$1"
    if [[ -r "$1" && -f "$1" ]]; then
        cat "$1"
    else
        echo "File missing or unreadable"
    fi
}

collect_env_info() {
    local out_file="$1"
    print_info "collecting environment info ..."
    {
        local os_info os_name
        if [[ -f /etc/os-release ]]; then
            os_info=$(cat /etc/os-release)
            os_name=$(sed -nE 's/^PRETTY_NAME="?([^"]*)"?$/\1/p' <<< "$os_info")
        else
            os_info=$(run_or_skip "lsb_release" lsb_release -a)
            os_name=$(sed -n 's/^Description:[[:space:]]*//p' <<< "$os_info")
        fi

        echo "MemFabric Environment Report"
        echo "============================================================================"
        printf '  %-18s %s\n' \
            "Collected at" "$(date '+%Y-%m-%d %H:%M:%S %Z')" \
            "Hostname" "$(uname -n 2>/dev/null || echo N/A)" \
            "Collector" "$(whoami 2>/dev/null || echo N/A)" \
            "OS" "${os_name:-N/A}" \
            "Kernel" "$(uname -r 2>/dev/null || echo N/A)" \
            "Architecture" "$(uname -m 2>/dev/null || echo N/A)"

        local mf_info mc_info driver_info toolkit_info compiler_info cann_info=""
        local vllm_info vllm_ascend_info sglang_info
        mf_info=$(print_pkg_version memfabric_hybrid)
        mc_info=$(print_pkg_version memcache_hybrid)
        driver_info=$(read_version_file "$ASCEND_DRIVER_INFO")
        toolkit_info=$(read_version_file /usr/local/Ascend/cann/aarch64-linux/ascend_toolkit_install.info)
        compiler_info=$(read_version_file /usr/local/Ascend/cann/compiler/version.info)
        local cann_path="${ASCEND_HOME_PATH:-$ASCEND_TOOLKIT_DIR}"
        if [[ -f "$cann_path/version.info" ]]; then
            cann_info=$(read_version_file "$cann_path/version.info")
        elif [[ -f "$ASCEND_TOOLKIT_DIR/version.info" ]]; then
            cann_info=$(read_version_file "$ASCEND_TOOLKIT_DIR/version.info")
        fi
        vllm_info=$(run_or_skip "pip3 show vllm" pip3 show vllm)
        vllm_ascend_info=$(run_or_skip "pip3 show vllm_ascend" pip3 show vllm_ascend)
        sglang_info=$(run_or_skip "pip3 show sglang" pip3 show sglang)

        print_env_section "01  Version summary"
        print_version_row "MemFabric" "$mf_info"
        print_version_row "MemCache" "$mc_info"
        print_version_row "HDK / Driver" "$driver_info"
        if [[ -n "$cann_info" ]]; then
            print_version_row "CANN" "$cann_info"
        fi
        print_version_row "CANN Toolkit" "$toolkit_info"
        print_version_row "CANN Compiler" "$compiler_info"
        print_version_row "vLLM" "$vllm_info"
        print_version_row "vLLM Ascend" "$vllm_ascend_info"
        print_version_row "SGLang" "$sglang_info"

        print_env_section "02  NPU devices"
        if command -v npu-smi &>/dev/null; then
            npu-smi info 2>/dev/null || echo "npu-smi info failed"
        else
            echo "npu-smi not found in PATH"
        fi

        print_env_section "03  Runtime environment"
        local env_keys=(
            MMC_META_CONFIG_PATH MMC_LOCAL_CONFIG_PATH MEMCACHE_HYBRID_HOME_PATH
            ASCEND_HOME_PATH ASCEND_PROCESS_LOG_PATH ASCEND_RT_VISIBLE_DEVICES
            ASCEND_GLOBAL_LOG_LEVEL ASCEND_LOCAL_COMM_RES ASCEND_GLOBAL_RESOURCE_CONFIG TASK_QUEUE_ENABLE
            HCCL_IF_IP HCCL_SOCKET_IFNAME HCCL_ALGO HCCL_EXEC_TIMEOUT HCCL_CONNECT_TIMEOUT
            HCCL_BUFFSIZE HCCL_DFS_CONFIG HCCL_INTRA_ROCE_ENABLE
            GLOO_SOCKET_IFNAME TP_SOCKET_IFNAME
            VLLM_RPC_TIMEOUT VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS VLLM_ASCEND_ENABLE_FLASHCOMM1
            VLLM_ASCEND_ENABLE_PREFETCH_MLP VLLM_USE_FASTOKENS VLLM_DISABLE_COMPILE_CACHE
            OMP_PROC_BIND OMP_NUM_THREADS PYTORCH_NPU_ALLOC_CONF PYTHONHASHSEED PROMETHEUS_MULTIPROC_DIR
            LD_LIBRARY_PATH PYTHON_HOME PYTHON_LIB_DIR
            http_proxy HTTP_PROXY https_proxy HTTPS_PROXY ftp_proxy FTP_PROXY
        )
        local k
        local unset_keys=()
        for k in "${env_keys[@]}"; do
            if [[ -z "${!k:-}" ]]; then
                unset_keys+=("$k")
            elif [[ "$k" == LD_LIBRARY_PATH ]]; then
                printf '  %s (search order)\n' "$k"
                awk -F: '{for (i = 1; i <= NF; i++) print "    " ($i == "" ? "(empty entry)" : $i)}' <<< "$LD_LIBRARY_PATH"
            else
                printf '  %-34s = %s\n' "$k" "${!k}"
            fi
        done
        if (( ${#unset_keys[@]} )); then
            printf '\nUnset (%d)\n' "${#unset_keys[@]}"
            printf '  %-36s %s\n' "${unset_keys[@]}"
        fi

        print_env_section "04  MemFabric and MemCache processes"
        local procs
        procs=$(pgrep -fa "mmc_meta_service|memcache_hybrid|memfabric" 2>/dev/null | grep -Fv -- "$SCRIPT_NAME" || true)
        if [[ -n "$procs" ]]; then
            echo "$procs"
        else
            echo "no matching processes found"
        fi

        print_env_section "05  System resources"
        echo "Memory"
        free -h 2>/dev/null || echo "free not available"
        printf '\nDisk usage\n'
        df -h 2>/dev/null || echo "df failed"

        print_env_section "06  Version details"
        printf '%s\n\n' "$mf_info" "$mc_info" "$driver_info"
        if [[ -f "$ASCEND_INSTALL_INFO" ]]; then
            read_version_file "$ASCEND_INSTALL_INFO"
            echo ""
        fi
        if [[ -n "$cann_info" ]]; then
            printf '%s\n\n' "$cann_info"
        fi
        printf '%s\n\n' "$toolkit_info" "$compiler_info"
        printf '[pip3 show vllm]\n%s\n\n' "$vllm_info"
        printf '[pip3 show vllm_ascend]\n%s\n\n' "$vllm_ascend_info"
        printf '[pip3 show sglang]\n%s\n\n' "$sglang_info"
        printf '[OS]\n%s\n\n' "$os_info"
        echo "[Kernel]"
        uname -a 2>/dev/null || echo "uname failed"

        print_env_section "07  Network interfaces"
        ip -brief addr 2>/dev/null || ifconfig -a 2>/dev/null || echo "network tools not available"
    } > "$out_file" 2>&1
    print_ok "environment info -> $(basename "$out_file")"
}

# ---- Config file collection ------------------------------------------------
collect_config_files() {
    local dest_dir="$1"
    mkdir -p "$dest_dir"

    local meta_cfg="${MMC_META_CONFIG_PATH:-${MEMCACHE_INSTALL_DIR}/latest/config/mmc-meta.conf}"
    local local_cfg="${MMC_LOCAL_CONFIG_PATH:-${MEMCACHE_INSTALL_DIR}/latest/config/mmc-local.conf}"

    for cfg in "$meta_cfg" "$local_cfg"; do
        if [[ -f "$cfg" ]]; then
            cp -a "$cfg" "$dest_dir/" 2>/dev/null && print_ok "config: $(basename "$cfg")"
        fi
    done

    echo "===== hccl_rootinfo.json ====="
    if [[ ! -f "$HCCL_ROOTINFO_FILE" ]]; then
        print_warn "config not found: $HCCL_ROOTINFO_FILE"
    elif cp -a "$HCCL_ROOTINFO_FILE" "$dest_dir/" 2>/dev/null; then
        print_ok "config: $(basename "$HCCL_ROOTINFO_FILE")"
    else
        print_error "failed to copy config: source=$HCCL_ROOTINFO_FILE, destination=$dest_dir"
    fi
    echo ""
}

# ---- Log directory collection ----------------------------------------------
# Usage: collect_log_dir <source_dir> <dest_dir> <label> <summary_file> [--ptracer-dir <dir>]...
collect_log_dir() {
    local src_dir="$1"
    local dest_dir="$2"
    local label="$3"
    local summary_file="$4"
    shift 4

    local selector="${SCRIPT_DIR}/log_selector.py"
    if [[ ! -f "$selector" ]]; then
        print_error "failed to collect ${label}: selector is missing, path=$selector"
        printf '%s status: failed because selector was missing\n\n' "$label" >> "$summary_file"
        return
    fi
    if ! command -v python3 &>/dev/null; then
        print_error "failed to collect ${label}: python3 is not available, source=$src_dir"
        printf '%s status: failed because python3 was unavailable\n\n' "$label" >> "$summary_file"
        return
    fi

    if ! python3 "$selector" --source "$src_dir" --destination "$dest_dir" --summary "$summary_file" \
        --label "$label" --hours "$LOG_HOURS" --max-size-mb "$MAX_SIZE_MB" "$@"; then
        print_error "failed to collect ${label}: source=$src_dir, hours=$LOG_HOURS"
        printf '%s status: failed during selection or copy\n\n' "$label" >> "$summary_file"
    fi
}

# ---- dmesg collection -------------------------------------------------------
collect_dmesg() {
    local out_file="$1"
    local summary_file="$2"
    local since="${LOG_HOURS} hours ago"
    local status
    {
        echo "=== dmesg (kernel ring buffer) ==="
        echo "Collected at: $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "Time range: last ${LOG_HOURS} hours"
        echo ""
        if dmesg --since "$since" 2>/dev/null; then
            status="collected from dmesg"
        elif command -v journalctl &>/dev/null; then
            echo "[dmesg unavailable, falling back to journalctl -k --since '$since']"
            if journalctl -k --since "$since" --no-pager 2>/dev/null; then
                status="collected from journalctl"
            else
                echo "journalctl also failed"
                status="failed because dmesg and journalctl were unavailable"
            fi
        else
            echo "dmesg not available (may require root privileges)"
            status="failed because dmesg was unavailable"
        fi
    } > "$out_file" 2>&1
    printf 'Kernel logs time range: last %s hours\nKernel logs status: %s\n\n' \
        "$LOG_HOURS" "$status" >> "$summary_file"
    if [[ "$status" == failed* ]]; then
        print_warn "kernel logs were not collected; details -> $(basename "$out_file")"
    else
        print_ok "kernel logs -> $(basename "$out_file")"
    fi
}

# ---- Main -------------------------------------------------------------------
main() {
    parse_args "$@"

    if [[ ! -d "$OUTPUT_DIR" ]]; then
        print_error "output directory does not exist: $OUTPUT_DIR"
        exit 1
    fi

    local staging_dir
    staging_dir="${OUTPUT_DIR}/${ARCHIVE_PREFIX}_${TIMESTAMP}"
    local log_summary="${staging_dir}.log_summary"
    if [[ -e "${staging_dir}.tar.gz" || -e "$log_summary" ]] || ! mkdir "$staging_dir"; then
        print_error "failed to create staging directory or output already exists: $staging_dir"
        exit 1
    fi
    mkdir -p "$staging_dir/logs"
    chmod 750 "$staging_dir"

    print_info "staging directory: $staging_dir"
    print_info "output archive will be: ${staging_dir}.tar.gz"
    echo ""

    # 1. Environment info
    collect_env_info "${staging_dir}/env_info.txt"

    # 2. Config files (bonus: useful for troubleshooting, contains only paths)
    collect_config_files "${staging_dir}/config"

    # 3. Log directories
    echo ""
    collect_log_dir "$MEMFABRIC_LOG_DIR" "${staging_dir}/logs/memfabric_hybrid" "MemFabric logs" "$log_summary"
    collect_log_dir "$MEMCACHE_LOG_DIR" "${staging_dir}/logs/memcache_hybrid" "MemCache logs" "$log_summary"

    if [[ "$COLLECT_PLOG" == "y" ]]; then
        collect_log_dir "$ASCEND_LOG_DIR" "${staging_dir}/logs/plog" "Ascend logs" "$log_summary" \
            --ptracer-dir "$MEMFABRIC_LOG_DIR" --ptracer-dir "$MEMCACHE_LOG_DIR/ptrace"
    else
        print_info "skip Ascend logs (--no-plog)"
        printf 'Ascend logs status: skipped by --no-plog\n\n' >> "$log_summary"
    fi

    # 4. dmesg
    echo ""
    if [[ "$COLLECT_DMESG" == "y" ]]; then
        collect_dmesg "${staging_dir}/logs/dmesg.log" "$log_summary"
    else
        print_info "skip dmesg (--no-dmesg)"
        printf 'Kernel logs status: skipped by --no-dmesg\n\n' >> "$log_summary"
    fi

    # 5. Write a manifest with collection summary
    local manifest="${staging_dir}/MANIFEST.txt"
    {
        echo "MemCache Log Dump Manifest"
        echo "Generated:   $(date '+%Y-%m-%d %H:%M:%S %Z')"
        echo "Hostname:     $(hostname 2>/dev/null || echo N/A)"
        echo "Staging dir:  $staging_dir"
        echo "Log window:   last $LOG_HOURS hours"
        echo "Ascend logs:  $ASCEND_LOG_DIR"
        if [[ -f "$log_summary" ]]; then
            cat "$log_summary"
        fi
        echo ""
        echo "Contents:"
        (cd "$staging_dir" && find . -maxdepth 2 \( -type f -o -type d \) | sort)
        echo ""
        echo "Total size:"
        du -sh "$staging_dir" 2>/dev/null || echo "unknown"
    } > "$manifest" 2>&1
    rm -f "$log_summary"

    # 6. Create tar.gz archive
    echo ""
    print_info "creating archive ..."
    local archive="${staging_dir}.tar.gz"
    if tar czf "$archive" -C "$OUTPUT_DIR" "$(basename "$staging_dir")" 2>/dev/null; then
        chmod 640 "$archive"
        print_ok "archive created: $archive"
        local arch_size
        arch_size=$(du -sh "$archive" 2>/dev/null | awk '{print $1}')
        print_info "archive size: ${arch_size}"
    else
        print_error "failed to create archive"
        exit 1
    fi

    echo ""
    print_ok "collected files: $staging_dir"
    print_ok "done. share this archive with support: $archive"
}

main "$@"
