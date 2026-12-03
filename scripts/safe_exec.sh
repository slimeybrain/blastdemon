#!/usr/bin/env bash
# ==============================================================================
# BlastDaemon Hardened Workstation-Safe Execution Wrapper (scripts/safe_exec.sh)
# ==============================================================================
# Enforces OS-level cgroup memory/swap/CPU caps, CPU core affinity, idle I/O
# priority, global single-flight build/GPU flock locks, pre-flight RAM/VRAM
# headroom gates, and worktree-portable ccache hits so background agent builds
# and verification runs NEVER freeze, swap-thrash, or OOM the workstation.
#
# Usage:
#   ./scripts/safe_exec.sh <build|gpu|cpu> <command> [args...]
# ==============================================================================
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <build|gpu|cpu> <command> [args...]" >&2
    exit 64
fi

MODE="$1"
shift

case "${MODE}" in
    build|gpu|cpu) ;;
    *)
        echo "[safe_exec] ERROR: Invalid mode '${MODE}'. Expected: build | gpu | cpu" >&2
        exit 64
        ;;
esac

# Tunable safety limits (strict defaults leaving >=8 GiB RAM & 8 of 12 cores free)
MEM_HIGH="${BLAST_MEM_HIGH:-6G}"
MEM_MAX="${BLAST_MEM_MAX:-7G}"
CPU_QUOTA="${BLAST_CPU_QUOTA:-350%}"
CPU_CORES="${BLAST_CPU_CORES:-0-3}"
MIN_FREE_RAM_MB="${BLAST_MIN_FREE_RAM_MB:-8192}"
MIN_FREE_VRAM_MB="${BLAST_MIN_FREE_VRAM_MB:-4096}"
WAIT_HEADROOM_SEC="${BLAST_WAIT_HEADROOM_SEC:-90}"
LOCK_TIMEOUT_SEC="${BLAST_LOCK_TIMEOUT_SEC:-900}"

# Resolve repository / worktree root for portable ccache direct hits
REPO_ROOT="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
export CCACHE_BASEDIR="${REPO_ROOT}"
export CCACHE_NOHASHDIR="true"
export CCACHE_SLOPPINESS="pch_defines,time_macros,include_file_mtime,include_file_ctime"

# Bound OpenMP & CMake/Make parallelism inside caged jobs
export OMP_NUM_THREADS="${BLAST_OMP_THREADS:-2}"
export OMP_PROC_BIND="false"
export MAX_JOBS="${BLAST_MAX_JOBS:-2}"
export JOBS="${BLAST_MAX_JOBS:-2}"
export CMAKE_BUILD_PARALLEL_LEVEL="${BLAST_MAX_JOBS:-2}"
export BLAST_SAFE_BUILD="ON"

get_avail_ram_mb() {
    awk '/^MemAvailable:/ { printf "%d\n", $2 / 1024 }' /proc/meminfo
}

get_swap_free_mb() {
    awk '/^SwapFree:/ { printf "%d\n", $2 / 1024 }' /proc/meminfo
}

get_swap_total_mb() {
    awk '/^SwapTotal:/ { printf "%d\n", $2 / 1024 }' /proc/meminfo
}

get_free_vram_mb() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo "0"
    else
        echo "0"
    fi
}

wait_for_headroom() {
    local elapsed=0
    while true; do
        local avail_ram swap_free swap_total
        avail_ram="$(get_avail_ram_mb)"
        swap_free="$(get_swap_free_mb)"
        swap_total="$(get_swap_total_mb)"
        local vram_ok=1
        local swap_ok=1
        local free_vram="N/A"

        if [[ "${MODE}" == "gpu" ]] && command -v nvidia-smi >/dev/null 2>&1; then
            free_vram="$(get_free_vram_mb)"
            if [[ -n "${free_vram}" && "${free_vram}" -lt "${MIN_FREE_VRAM_MB}" ]]; then
                vram_ok=0
            fi
        fi

        if [[ "${avail_ram}" -ge "${MIN_FREE_RAM_MB}" && "${vram_ok}" -eq 1 ]]; then
            return 0
        fi

        if [[ "${elapsed}" -ge "${WAIT_HEADROOM_SEC}" ]]; then
            echo "[safe_exec] ABORT (headroom gate): MemAvailable=${avail_ram} MiB (min ${MIN_FREE_RAM_MB} MiB), SwapFree=${swap_free} MiB, FreeVRAM=${free_vram} MiB (min ${MIN_FREE_VRAM_MB} MiB)." >&2
            exit 75
        fi

        echo "[safe_exec] Waiting for headroom (MemAvailable=${avail_ram}/${MIN_FREE_RAM_MB} MiB, SwapFree=${swap_free} MiB, FreeVRAM=${free_vram} MiB)..." >&2
        sleep 5
        elapsed=$((elapsed + 5))
    done
}

# Build priority/affinity prefix
EXEC_PREFIX=()
if command -v taskset >/dev/null 2>&1; then
    EXEC_PREFIX+=(taskset -c "${CPU_CORES}")
fi
if command -v nice >/dev/null 2>&1; then
    EXEC_PREFIX+=(nice -n 15)
fi
if command -v ionice >/dev/null 2>&1; then
    EXEC_PREFIX+=(ionice -c 3)
fi

run_caged() {
    wait_for_headroom

    local avail_now dyn_max_mb eff_high eff_max
    avail_now="$(get_avail_ram_mb)"
    dyn_max_mb=$(( avail_now - 4096 ))
    if [[ "${dyn_max_mb}" -lt 2048 ]]; then
        dyn_max_mb=2048
    fi
    eff_high="${MEM_HIGH}"
    eff_max="${MEM_MAX}"
    if [[ "${MEM_MAX}" == "7G" && "${dyn_max_mb}" -lt 7168 ]]; then
        eff_max="${dyn_max_mb}M"
        eff_high="$(( dyn_max_mb * 85 / 100 ))M"
    fi

    if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope --quiet true 2>/dev/null; then
        systemd-run --user --scope --quiet \
            -p "MemoryHigh=${eff_high}" \
            -p "MemoryMax=${eff_max}" \
            -p "MemorySwapMax=0" \
            -p "CPUQuota=${CPU_QUOTA}" \
            -- "${EXEC_PREFIX[@]}" "$@"
    else
        echo "[safe_exec] WARN: systemd-run --user unavailable; falling back to ulimit -v (12 GiB)" >&2
        (
            ulimit -v $((12 * 1024 * 1024))
            exec "${EXEC_PREFIX[@]}" "$@"
        )
    fi
}

# Acquire global single-flight lock for build or gpu modes
if [[ "${MODE}" == "build" ]]; then
    exec 9>"/tmp/blast_build.lock"
    if ! flock -w "${LOCK_TIMEOUT_SEC}" 9; then
        echo "[safe_exec] ERROR: Timed out waiting for /tmp/blast_build.lock after ${LOCK_TIMEOUT_SEC}s" >&2
        exit 75
    fi
    run_caged "$@"
elif [[ "${MODE}" == "gpu" ]]; then
    exec 9>"/tmp/blast_gpu.lock"
    if ! flock -w "${LOCK_TIMEOUT_SEC}" 9; then
        echo "[safe_exec] ERROR: Timed out waiting for /tmp/blast_gpu.lock after ${LOCK_TIMEOUT_SEC}s" >&2
        exit 75
    fi
    run_caged "$@"
else
    run_caged "$@"
fi
