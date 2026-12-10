#!/bin/bash
# clean_stale_env.sh — Clean stale processes and IPC resources before Mooncake tests.
#
# Stale vLLM/EngineCore/mooncake_master processes from previous test runs can hold
# NPU device context and config store connections, causing "Map address failed
# (ret=-95)" and EngineCore initialization failures on the next run.
#
# Usage: bash aux_scripts/clean_stale_env.sh

set -u

echo "=== 1. Kill stale vLLM serve processes ==="
ps aux | grep -E 'vllm\.entrypoints|vllm serve' | grep -v grep | awk '{print $2}' | while read -r pid; do
    echo "  killing vllm serve PID $pid"
    kill -9 "$pid" 2>/dev/null || true
done

echo "=== 2. Kill stale VLLM::EngineCore processes ==="
pkill -9 -f 'VLLM::' 2>/dev/null && echo "  killed VLLM::EngineCore processes" || echo "  no VLLM::EngineCore processes"

echo "=== 3. Kill stale mooncake_master processes ==="
ps aux | grep -E 'mooncake_master' | grep -v grep | awk '{print $2}' | while read -r pid; do
    echo "  killing mooncake_master PID $pid"
    kill -9 "$pid" 2>/dev/null || true
done

echo "=== 4. Kill stale PD transfer test processes ==="
ps aux | grep -E 'python.*pd_transfer_test' | grep -v grep | awk '{print $2}' | while read -r pid; do
    echo "  killing stale pd_transfer PID $pid"
    kill -9 "$pid" 2>/dev/null || true
done

echo "=== 5. Kill stale mooncake integration test processes ==="
ps aux | grep -E 'python.*(vllm_integration_test|vllm_ttft_test)' | grep -v grep | awk '{print $2}' | while read -r pid; do
    echo "  killing stale integration test PID $pid"
    kill -9 "$pid" 2>/dev/null || true
done

echo "=== 6. Clean shared memory and IPC ==="
rm -f /dev/shm/mf_dram_* /dev/shm/memfabric_hybrid_* /dev/shm/mf_pd /dev/shm/psm_* /dev/shm/sem.mp-* 2>/dev/null
echo "  cleaned /dev/shm"

# Clean System V IPC (if any)
ipcs -m 2>/dev/null | awk 'NR>3 && $2 ~ /^[0-9]+$/ {print $2}' | xargs -r ipcrm -m 2>/dev/null
ipcs -s 2>/dev/null | awk 'NR>3 && $2 ~ /^[0-9]+$/ {print $2}' | xargs -r ipcrm -s 2>/dev/null

echo "=== 7. Verify clean ==="
sleep 1
REMAINING_VLLM=$(ps aux | grep -E 'vllm\.entrypoints|VLLM::' | grep -v grep | wc -l)
REMAINING_MASTER=$(ps aux | grep -E 'mooncake_master' | grep -v grep | wc -l)
SHM_FILES=$(ls /dev/shm/mf_dram_* /dev/shm/memfabric_hybrid_* /dev/shm/mf_pd 2>/dev/null | wc -l)
echo "  remaining vllm processes: $REMAINING_VLLM"
echo "  remaining mooncake_master: $REMAINING_MASTER"
echo "  remaining shm files: $SHM_FILES"

if [[ "$REMAINING_VLLM" -eq 0 && "$REMAINING_MASTER" -eq 0 && "$SHM_FILES" -eq 0 ]]; then
    echo "=== CLEAN ==="
else
    echo "=== WARNING: some resources remain ==="
fi
