// SPDX-License-Identifier: MIT
// Unit and 2-GPU partial-failure rollback tests for --control-bank toggle in strata-dsv41.
#include "ds4_cb_toggle.cuh"

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <string>
#include <vector>

using namespace strata::ds4;

namespace {

#define CHECK_CUDA(call) do {                                                        \
    cudaError_t _rc = (call);                                                        \
    if (_rc != cudaSuccess) {                                                        \
        std::fprintf(stderr, "FAIL %s:%d CUDA: %s\n", __FILE__, __LINE__,            \
                     cudaGetErrorString(_rc));                                       \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

#define CHECK(cond, msg) do {                                                        \
    if (!(cond)) {                                                                   \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));         \
        std::exit(1);                                                                \
    }                                                                                \
} while (0)

int read_flag(const CbDevSlot& s) {
    int v = -1;
    CHECK_CUDA(cudaSetDevice(s.dev_id));
    CHECK_CUDA(cudaMemcpy(&v, s.en_dev, sizeof(int), cudaMemcpyDeviceToHost));
    return v;
}

void test_2gpu_toggle_and_rollback() {
    std::vector<CbDevSlot> devs(2);
    const int one = 1;
    for (int i = 0; i < 2; ++i) {
        devs[i].dev_id = i;
        CHECK_CUDA(cudaSetDevice(i));
        CHECK_CUDA(cudaStreamCreate(&devs[i].st));
        CHECK_CUDA(cudaMalloc(&devs[i].en_dev, sizeof(int)));
        CHECK_CUDA(cudaMemcpy(devs[i].en_dev, &one, sizeof(int), cudaMemcpyHostToDevice));
    }

    bool cur_on = true;
    bool dirty = false;
    std::string err;

    // 1. Normal toggle on -> off -> on
    CHECK(ds4_cb_toggle_devices(devs, cur_on, dirty, false, err), "normal toggle on->off failed");
    CHECK(!cur_on && !dirty, "state must be off & clean");
    CHECK(read_flag(devs[0]) == 0 && read_flag(devs[1]) == 0, "both GPUs must read 0");

    CHECK(ds4_cb_toggle_devices(devs, cur_on, dirty, true, err), "normal toggle off->on failed");
    CHECK(cur_on && !dirty, "state must be on & clean");
    CHECK(read_flag(devs[0]) == 1 && read_flag(devs[1]) == 1, "both GPUs must read 1");
    std::printf("PASS: test_2gpu_normal_toggle\n");

    // 2. Partial failure on GPU 1 when toggling on -> off:
    //    GPU 0 gets 0, GPU 1 fails -> GPU 0 must be rolled back to 1, cur_on stays true, dirty cleared.
    err.clear();
    CHECK(!ds4_cb_toggle_devices(devs, cur_on, dirty, false, err, /*fail_dev=*/1),
          "toggle must fail when GPU 1 fails");
    CHECK(cur_on && !dirty, "cur_on must remain true and clean after verified rollback");
    CHECK(read_flag(devs[0]) == 1 && read_flag(devs[1]) == 1,
          "GPU 0 must be rolled back to 1 and GPU 1 remain 1");
    // Repeating the previous key (on) must keep both GPUs at 1
    CHECK(ds4_cb_toggle_devices(devs, cur_on, dirty, true, err), "repeating previous key must succeed");
    CHECK(read_flag(devs[0]) == 1 && read_flag(devs[1]) == 1, "both GPUs still 1 after repeating key");
    std::printf("PASS: test_2gpu_partial_fail_verified_rollback (%s)\n", err.c_str());

    // 3. GPU 1 fails at sync AFTER its copy already landed:
    //    Rollback must restore EVERY device (including GPU 1!) back to 1.
    err.clear();
    CHECK(!ds4_cb_toggle_devices(devs, cur_on, dirty, false, err, /*fail_dev=*/-1, /*fail_rollback_dev=*/-1, /*fail_sync_dev=*/1),
          "toggle must fail when GPU 1 sync fails");
    CHECK(cur_on && !dirty, "cur_on must remain true and clean after all-device rollback");
    CHECK(read_flag(devs[0]) == 1 && read_flag(devs[1]) == 1,
          "both GPU 0 and GPU 1 must be rolled back to 1 after GPU 1 sync failure");
    std::printf("PASS: test_2gpu_sync_fail_rolls_back_all_devices (%s)\n", err.c_str());

    // 4. Partial failure on GPU 1 AND rollback failure on GPU 0 -> dirty stays true.
    //    Then a switch that fails on GPU 0 while dirty is already true MUST still roll back all
    //    devices (and keep dirty=true if rollback fails, or heal all devices if rollback succeeds).
    err.clear();
    CHECK(!ds4_cb_toggle_devices(devs, cur_on, dirty, false, err, /*fail_dev=*/1, /*fail_rollback_dev=*/0),
          "toggle must fail when GPU 1 and rollback fail");
    CHECK(cur_on && dirty, "dirty must remain true when rollback failed");
    CHECK(read_flag(devs[0]) == 0 && read_flag(devs[1]) == 1, "GPU 0 was flipped before rollback failed");
    // Fail on GPU 0 while dirty is already true AND rollback also fails on GPU 0 -> dirty MUST stay true!
    err.clear();
    CHECK(!ds4_cb_toggle_devices(devs, cur_on, dirty, false, err, /*fail_dev=*/0, /*fail_rollback_dev=*/0),
          "toggle must fail on GPU 0 while dirty");
    CHECK(cur_on && dirty, "dirty must stay true when GPU 0 fails and rollback fails");
    CHECK(read_flag(devs[0]) == 0 && read_flag(devs[1]) == 1, "GPU 0 still 0 while dirty");
    // Repeating the previous key (on) MUST re-upload and heal GPU 0 back to 1
    CHECK(ds4_cb_toggle_devices(devs, cur_on, dirty, true, err), "repeat previous key must heal dirty state");
    CHECK(cur_on && !dirty, "dirty must clear once all GPUs succeed");
    CHECK(read_flag(devs[0]) == 1 && read_flag(devs[1]) == 1, "GPU 0 must be healed back to 1");
    std::printf("PASS: test_2gpu_dirty_state_preserved_on_gpu0_fail_and_heals_on_repeat_key\n");

    for (int i = 0; i < 2; ++i) {
        CHECK_CUDA(cudaSetDevice(i));
        cudaFree(devs[i].en_dev);
        cudaStreamDestroy(devs[i].st);
    }
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("SKIP: need >= 2 CUDA GPUs for 2-GPU control-bank toggle tests (found %d)\n", ndev);
        return 77;
    }
    test_2gpu_toggle_and_rollback();
    std::printf("ALL ds4_control_bank_test CHECKS PASSED\n");
    return 0;
}
