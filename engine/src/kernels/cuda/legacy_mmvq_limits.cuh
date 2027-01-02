// SPDX-License-Identifier: MIT
#pragma once

// These limits only affect legacy kernel instantiation and register allocation.
// A one-block minimum lets ptxas spend registers on live accumulators instead of
// targeting higher occupancy at the cost of local memory traffic.
#ifdef STRATA_LEGACY_MMVQ_MAX_T
#define STRATA_MMVQ_BOUNDS(threads, ...) __launch_bounds__(threads, 1)
#else
#define STRATA_LEGACY_MMVQ_MAX_T STRATA_VERIFY_MAX_T
#define STRATA_MMVQ_BOUNDS(...) __launch_bounds__(__VA_ARGS__)
#endif
