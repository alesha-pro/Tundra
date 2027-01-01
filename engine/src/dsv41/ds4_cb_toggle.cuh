// SPDX-License-Identifier: MIT
// Shared multi-GPU control-bank enable/disable toggle with rollback and dirty tracking.
#pragma once

#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace strata::ds4 {

struct CbDevSlot {
    int dev_id = 0;
    int* en_dev = nullptr;
    cudaStream_t st = nullptr;
};

// Toggle control-bank enable flags across all devices.
// - Checks cudaSetDevice, cudaMemcpyAsync, and cudaStreamSynchronize on every device.
// - If `!dirty && want_on == cur_on`, returns true without touching GPUs.
// - On any failure, marks `dirty = true` and rolls back EVERY device to `cur_on ? 1 : 0`.
//   If all devices roll back and synchronize cleanly, clears `dirty = false`
//   (all devices verified back at `cur_on`); otherwise leaves `dirty = true` so the next call
//   cannot skip re-uploading even for `cur_on`.
// Optional `fail_dev` / `fail_sync_dev` / `fail_rollback_dev` are test-only injection hooks (production passes -1).
inline bool ds4_cb_toggle_devices(const std::vector<CbDevSlot>& devs, bool& cur_on, bool& dirty,
                                  bool want_on, std::string& err, int fail_dev = -1,
                                  int fail_rollback_dev = -1, int fail_sync_dev = -1) {
    if (!dirty && want_on == cur_on) return true;
    const int want_v = want_on ? 1 : 0;
    const int old_v = cur_on ? 1 : 0;
    bool ok = true;
    for (size_t i = 0; i < devs.size(); ++i) {
        const CbDevSlot& d = devs[i];
        if ((int) i == fail_dev) {
            err = "injected control-bank upload failure on CUDA" + std::to_string(d.dev_id);
            ok = false;
            break;
        }
        cudaError_t rc = cudaSetDevice(d.dev_id);
        if (rc != cudaSuccess) {
            err = "control bank: cudaSetDevice(CUDA" + std::to_string(d.dev_id) + ") failed: " + cudaGetErrorString(rc);
            ok = false;
            break;
        }
        rc = cudaMemcpyAsync(d.en_dev, &want_v, sizeof(int), cudaMemcpyHostToDevice, d.st);
        if (rc != cudaSuccess) {
            err = "control bank: cudaMemcpyAsync(CUDA" + std::to_string(d.dev_id) + ") failed: " + cudaGetErrorString(rc);
            ok = false;
            break;
        }
        rc = cudaStreamSynchronize(d.st);
        if (rc != cudaSuccess || (int) i == fail_sync_dev) {
            err = (int) i == fail_sync_dev
                      ? ("injected control-bank sync failure on CUDA" + std::to_string(d.dev_id))
                      : ("control bank: cudaStreamSynchronize(CUDA" + std::to_string(d.dev_id) + ") failed: " + cudaGetErrorString(rc));
            ok = false;
            break;
        }
    }
    if (ok) {
        cur_on = want_on;
        dirty = false;
        return true;
    }
    // Partial failure: mark dirty and roll back EVERY device to old_v.
    dirty = true;
    bool rollback_ok = true;
    for (size_t j = 0; j < devs.size(); ++j) {
        const CbDevSlot& d = devs[j];
        if ((int) j == fail_rollback_dev) {
            rollback_ok = false;
            continue;
        }
        if (cudaSetDevice(d.dev_id) != cudaSuccess ||
            cudaMemcpyAsync(d.en_dev, &old_v, sizeof(int), cudaMemcpyHostToDevice, d.st) != cudaSuccess ||
            cudaStreamSynchronize(d.st) != cudaSuccess) {
            rollback_ok = false;
        }
    }
    if (rollback_ok) dirty = false;
    return false;
}

}  // namespace strata::ds4
