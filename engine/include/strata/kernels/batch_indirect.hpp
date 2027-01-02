// SPDX-License-Identifier: MIT
#pragma once

#include "strata/kernels/batch_step_desc.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

namespace strata::kernels {

bool sample_tokens_indirect(const BatchStepDesc* step, int rows, const float* logits, int vocab,
                            void* scratch, size_t scratch_bytes, int32_t* out, void* stream);

void ple_postops_indirect(float* key, float* hidden, const float* value, const BatchStepDesc* step,
                          const PleWeights& w, float* query_norm, float* gated, float* gate, int T,
                          float* snap, void* stream);

void qsa_indexer_indirect(const BatchStepDesc* step, int runs, int layer, const float* raw,
                          const int32_t* pos, int stride, const float* gamma, float epsilon,
                          float* pooled, float* journal, int max_cells, const QsaShapes& s,
                          const RopeScaling& scaling, bool replay, void* stream);

void qsa_scores_indirect(const BatchStepDesc* step, int rows, int layer, const float* pooled,
                         const float* query, const int32_t* steps, int64_t max_blocks,
                         const QsaShapes& s, float* out, void* stream);

}  // namespace strata::kernels
