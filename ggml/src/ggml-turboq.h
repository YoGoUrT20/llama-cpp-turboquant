#pragma once

// TurboQuant: KV cache quantization via random orthogonal rotation + Max-Lloyd codebook
// Reference: "TurboQuant" (arXiv 2504.19874)
//
// Uses a dense Haar-distributed orthogonal matrix Q generated via QR(Gaussian).
// Designed for KV cache head dimensions (64-128), where Q is tiny (~64KB).
//
// Convention (matching paper Algorithm 1):
//   Forward:  y = Q · x       (rotate into codebook domain)
//   Inverse:  x = Q^T · y     (rotate back to original domain)

#include "ggml.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void turboq_rotate_forward(float * y, const float * x, int64_t d, uint64_t seed);
void turboq_rotate_inverse(float * x, const float * y, int64_t d, uint64_t seed);
uint64_t turboq_seed_from_row(int64_t row_idx);

void ggml_vec_dot_tbq3_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);
void ggml_vec_dot_tbq4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
