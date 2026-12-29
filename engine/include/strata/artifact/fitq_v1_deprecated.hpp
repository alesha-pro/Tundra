// SPDX-License-Identifier: MIT
// include/strata/artifact/fitq_v1_deprecated.hpp - DEPRECATED FITQ 1.0 binary container (.fitq) loader.
//
// Isolated behind TUNDRA_FITQ_V1 so legacy FITQ 1.0 container support can be removed cleanly once
// FITQ 2.0 sharded safetensors checkpoints become standard.
#pragma once

#include "strata/artifact/fitq_reader.hpp"

#include <string>

#if defined(__cplusplus) && !defined(TUNDRA_FITQ_V1_INTERNAL)
#define TUNDRA_FITQ_V1_CONTAINER_DEPRECATED \
    [[deprecated("FITQ 1.0 (.fitq container) is deprecated; migrate checkpoints to FITQ 2.0 sharded safetensors")]]
#else
#define TUNDRA_FITQ_V1_CONTAINER_DEPRECATED
#endif

namespace strata::artifact::fitq::v1_deprecated {

// Populate a FitqArchive from a legacy FITQ 1.0 .fitq binary container (version == 1).
TUNDRA_FITQ_V1_CONTAINER_DEPRECATED
bool open_v1_container(
    FitqArchive& archive,
    const std::string& fitq_file_path,
    const FitqOpenOptions& opts,
    std::string& err);

}  // namespace strata::artifact::fitq::v1_deprecated
