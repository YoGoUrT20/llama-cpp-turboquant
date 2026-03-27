// TurboQuant: Data-oblivious KV cache quantization via random orthogonal rotation + Max-Lloyd codebook
//
// Reference: "TurboQuant" (arXiv 2504.19874)
//
// Designed for KV cache quantization where the per-row dimension is head_dim
// (typically 64-128). At these dimensions, the dense rotation matrix Q is
// small (128² × 4 = 64KB) and QR decomposition takes microseconds.
//
// Algorithm (paper Algorithm 1, Q_mse):
//   1. Generate a Haar-distributed random orthogonal matrix Q via QR decomposition
//      of a d×d matrix with i.i.d. N(0,1) entries, with sign correction Q *= sign(diag(R)).
//   2. For each KV vector x: compute norm = ||x||₂, normalize u = x/norm.
//   3. Rotate: y = Q · u  (paper line 5: y <- Pi . x)
//   4. Scale by sqrt(d) to map N(0,1/d) → N(0,1), quantize to Lloyd-Max centroids.
//   5. Pack indices into block qs[]; store norm in block 0's d field.
//
// Dequantization (paper Algorithm 1, lines 8-10):
//   1. Unpack indices, look up centroids, scale by 1/sqrt(d).
//   2. Inverse rotate: x̃ = Q^T · ỹ  (paper line 10: x_tilde <- Pi^T . y_tilde)
//   3. Multiply by stored norm.
//
// The codebook in ggml-turboq-tables.h contains Lloyd-Max optimal centroids for N(0,1).
// This is equivalent to the paper's Beta((d-1)/2,(d-1)/2) codebook for d >= 64 (< 0.1% MSE).

#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-turboq.h"
#include "ggml-turboq-tables.h"
#include "ggml-quants.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <math.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>

// ---------------------------------------------------------------------------
// Thread-local storage portability
// ---------------------------------------------------------------------------

#if defined(__GNUC__) || defined(__clang__)
#define TURBOQ_TLS __thread
#elif defined(_MSC_VER)
#define TURBOQ_TLS __declspec(thread)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
#define TURBOQ_TLS _Thread_local
#else
#define TURBOQ_TLS
#endif

// ---------------------------------------------------------------------------
// splitmix64 PRNG
// ---------------------------------------------------------------------------

static inline uint64_t splitmix64_next(uint64_t * state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// ---------------------------------------------------------------------------
// Box-Muller: Generate i.i.d. N(0,1) floats from splitmix64
// ---------------------------------------------------------------------------

static void turboq_generate_gaussian(float * out, int64_t n, uint64_t seed) {
    uint64_t state = seed;
    int64_t i = 0;
    for (; i + 1 < n; i += 2) {
        double u1 = ((double)(splitmix64_next(&state) >> 11) + 0.5) / (double)(1ULL << 53);
        double u2 = ((double)(splitmix64_next(&state) >> 11) + 0.5) / (double)(1ULL << 53);
        double r  = sqrt(-2.0 * log(u1));
        double th = 2.0 * 3.14159265358979323846 * u2;
        out[i]     = (float)(r * cos(th));
        out[i + 1] = (float)(r * sin(th));
    }
    if (i < n) {
        double u1 = ((double)(splitmix64_next(&state) >> 11) + 0.5) / (double)(1ULL << 53);
        double u2 = ((double)(splitmix64_next(&state) >> 11) + 0.5) / (double)(1ULL << 53);
        double r  = sqrt(-2.0 * log(u1));
        double th = 2.0 * 3.14159265358979323846 * u2;
        out[i] = (float)(r * cos(th));
    }
}

// ---------------------------------------------------------------------------
// Householder QR with Haar sign correction
// A[d×d] column-major input (modified in place). Q_out[d×d] column-major output.
// Reference: Mezzadri (2007), "How to Generate Random Matrices from the Classical Compact Groups"
// ---------------------------------------------------------------------------

static void turboq_householder_qr(float * A, float * Q_out, int64_t d) {
    float * tau    = (float *)malloc(d * sizeof(float));
    float * r_sign = (float *)malloc(d * sizeof(float));

    for (int64_t k = 0; k < d; k++) {
        float norm_sq = 0.0f;
        for (int64_t i = k; i < d; i++) {
            float val = A[i + k * d];
            norm_sq += val * val;
        }
        float norm = sqrtf(norm_sq);

        float alpha = A[k + k * d];
        float sign_alpha = (alpha >= 0.0f) ? 1.0f : -1.0f;
        float u1 = alpha + sign_alpha * norm;

        // sign(R[k,k]) = -sign(alpha) for Haar correction
        r_sign[k] = -sign_alpha;

        float vtv = u1 * u1 + (norm_sq - alpha * alpha);
        if (vtv < 1e-30f) {
            tau[k] = 0.0f;
            continue;
        }
        tau[k] = 2.0f / vtv;
        A[k + k * d] = u1;

        for (int64_t j = k + 1; j < d; j++) {
            float dot = u1 * A[k + j * d];
            for (int64_t i = k + 1; i < d; i++) {
                dot += A[i + k * d] * A[i + j * d];
            }
            dot *= tau[k];
            A[k + j * d] -= dot * u1;
            for (int64_t i = k + 1; i < d; i++) {
                A[i + j * d] -= dot * A[i + k * d];
            }
        }
    }

    // Back-accumulate Q = H_1 · H_2 · ... · H_{d-1}
    memset(Q_out, 0, d * d * sizeof(float));
    for (int64_t i = 0; i < d; i++) Q_out[i + i * d] = 1.0f;

    for (int64_t k = d - 1; k >= 0; k--) {
        if (tau[k] == 0.0f) continue;
        float u1 = A[k + k * d];
        for (int64_t j = 0; j < d; j++) {
            float dot = u1 * Q_out[k + j * d];
            for (int64_t i = k + 1; i < d; i++) {
                dot += A[i + k * d] * Q_out[i + j * d];
            }
            dot *= tau[k];
            Q_out[k + j * d] -= dot * u1;
            for (int64_t i = k + 1; i < d; i++) {
                Q_out[i + j * d] -= dot * A[i + k * d];
            }
        }
    }

    // Haar sign correction: Q[:,j] *= sign(R[j,j])
    for (int64_t j = 0; j < d; j++) {
        if (r_sign[j] < 0.0f) {
            for (int64_t i = 0; i < d; i++) {
                Q_out[i + j * d] = -Q_out[i + j * d];
            }
        }
    }

    free(tau);
    free(r_sign);
}

// ---------------------------------------------------------------------------
// Rotation matrix cache (thread-local, keyed by dimension + seed)
// For KV cache with head_dim=128, Q is just 64KB — trivial to cache.
// ---------------------------------------------------------------------------

static TURBOQ_TLS float * tl_Q = NULL;
static TURBOQ_TLS int64_t tl_Q_dim = 0;
static TURBOQ_TLS uint64_t tl_Q_seed = 0;

static const float * turboq_get_rotation(int64_t d, uint64_t seed) {
    if (tl_Q != NULL && tl_Q_dim == d && tl_Q_seed == seed) {
        return tl_Q;
    }
    free(tl_Q);
    tl_Q = (float *)malloc(d * d * sizeof(float));
    tl_Q_dim = d;
    tl_Q_seed = seed;

    float * A = (float *)malloc(d * d * sizeof(float));
    turboq_generate_gaussian(A, d * d, seed);
    turboq_householder_qr(A, tl_Q, d);
    free(A);
    return tl_Q;
}

// ---------------------------------------------------------------------------
// Dense matvec: y = M · x and y = M^T · x  (M is d×d column-major)
// ---------------------------------------------------------------------------

static void matvec(float * y, const float * M, const float * x, int64_t d) {
    for (int64_t i = 0; i < d; i++) {
        float sum = 0.0f;
        for (int64_t j = 0; j < d; j++) {
            sum += M[i + j * d] * x[j];
        }
        y[i] = sum;
    }
}

static void matvec_t(float * y, const float * M, const float * x, int64_t d) {
    for (int64_t j = 0; j < d; j++) {
        float sum = 0.0f;
        for (int64_t i = 0; i < d; i++) {
            sum += M[i + j * d] * x[i];
        }
        y[j] = sum;
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

// The rotation matrix Q is a global parameter (same for all vectors), per the paper.
uint64_t turboq_seed_from_row(int64_t row_idx) {
    (void)row_idx;
    return 0x517cc1b727220a95ULL;
}

// Forward rotation: y = Q · x  (paper Algorithm 1, line 5: y <- Pi . x)
void turboq_rotate_forward(float * y, const float * x, int64_t d, uint64_t seed) {
    const float * Q = turboq_get_rotation(d, seed);
    matvec(y, Q, x, d);
}

// Inverse rotation: x = Q^T · y  (paper Algorithm 1, line 10: x_tilde <- Pi^T . y_tilde)
void turboq_rotate_inverse(float * x, const float * y, int64_t d, uint64_t seed) {
    const float * Q = turboq_get_rotation(d, seed);
    matvec_t(x, Q, y, d);
}

// ---------------------------------------------------------------------------
// Thread-local scratch buffers (two needed: one for rotated, one for unit/result)
// ---------------------------------------------------------------------------

static TURBOQ_TLS float * tl_buf = NULL;
static TURBOQ_TLS int64_t tl_buf_size = 0;

static float * turboq_get_scratch(int64_t n) {
    if (n > tl_buf_size) {
        free(tl_buf);
        tl_buf = (float *)malloc(n * sizeof(float));
        tl_buf_size = n;
    }
    return tl_buf;
}

static TURBOQ_TLS float * tl_buf2 = NULL;
static TURBOQ_TLS int64_t tl_buf2_size = 0;

static float * turboq_get_scratch2(int64_t n) {
    if (n > tl_buf2_size) {
        free(tl_buf2);
        tl_buf2 = (float *)malloc(n * sizeof(float));
        tl_buf2_size = n;
    }
    return tl_buf2;
}

// ---------------------------------------------------------------------------
// Scalar codebook quantization
// ---------------------------------------------------------------------------

static inline uint8_t quantize_scalar(float val, const float * boundaries, int n_boundaries) {
    for (int i = 0; i < n_boundaries; i++) {
        if (val < boundaries[i]) return (uint8_t)i;
    }
    return (uint8_t)n_boundaries;
}

static inline uint8_t quantize_scalar_3bit(float val) {
    return quantize_scalar(val, turboq_boundaries_3bit, 7);
}

static inline uint8_t quantize_scalar_4bit(float val) {
    return quantize_scalar(val, turboq_boundaries_4bit, 15);
}

// ---------------------------------------------------------------------------
// 3-bit packing/unpacking (8 indices → 3 bytes, LSB first)
// ---------------------------------------------------------------------------

static void pack_3bit(uint8_t * dst, const uint8_t * indices, int64_t n) {
    for (int64_t g = 0; g < n / 8; g++) {
        const uint8_t * idx = indices + g * 8;
        uint32_t bits = 0;
        for (int j = 0; j < 8; j++) bits |= ((uint32_t)(idx[j] & 0x7)) << (j * 3);
        dst[g * 3 + 0] = (uint8_t)(bits & 0xFF);
        dst[g * 3 + 1] = (uint8_t)((bits >> 8) & 0xFF);
        dst[g * 3 + 2] = (uint8_t)((bits >> 16) & 0xFF);
    }
}

static void unpack_3bit(uint8_t * indices, const uint8_t * src, int64_t n) {
    for (int64_t g = 0; g < n / 8; g++) {
        uint32_t bits = (uint32_t)src[g * 3] | ((uint32_t)src[g * 3 + 1] << 8) | ((uint32_t)src[g * 3 + 2] << 16);
        for (int j = 0; j < 8; j++) indices[g * 8 + j] = (uint8_t)((bits >> (j * 3)) & 0x7);
    }
}

// ---------------------------------------------------------------------------
// TBQ3_0: TurboQuant 3-bit (Q_mse)
// ---------------------------------------------------------------------------

void quantize_row_tbq3_0_ref(const float * GGML_RESTRICT x, block_tbq3_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TBQ == 0);
    const int64_t nb = k / QK_TBQ;

    float norm_sq = 0.0f;
    for (int64_t i = 0; i < k; i++) norm_sq += x[i] * x[i];
    float norm = sqrtf(norm_sq);
    if (norm < 1e-10f) norm = 1e-10f;

    float * unit = turboq_get_scratch(k);
    for (int64_t i = 0; i < k; i++) unit[i] = x[i] / norm;

    float * rotated = turboq_get_scratch2(k);
    uint64_t seed = turboq_seed_from_row(0);
    turboq_rotate_forward(rotated, unit, k, seed);

    float scale_up = sqrtf((float)k);
    uint8_t indices[QK_TBQ];
    for (int64_t b = 0; b < nb; b++) {
        for (int64_t j = 0; j < QK_TBQ; j++) {
            indices[j] = quantize_scalar_3bit(rotated[b * QK_TBQ + j] * scale_up);
        }
        pack_3bit(y[b].qs, indices, QK_TBQ);
        y[b].d = (b == 0) ? GGML_FP32_TO_FP16(norm) : 0;
    }
}

void dequantize_row_tbq3_0(const block_tbq3_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TBQ == 0);
    const int64_t nb = k / QK_TBQ;

    float norm = GGML_FP16_TO_FP32(x[0].d);
    float scale_down = 1.0f / sqrtf((float)k);

    float * rotated = turboq_get_scratch(k);
    uint8_t indices[QK_TBQ];
    for (int64_t b = 0; b < nb; b++) {
        unpack_3bit(indices, x[b].qs, QK_TBQ);
        for (int64_t j = 0; j < QK_TBQ; j++) {
            rotated[b * QK_TBQ + j] = turboq_codebook_3bit[indices[j]] * scale_down;
        }
    }

    float * result = turboq_get_scratch2(k);
    uint64_t seed = turboq_seed_from_row(0);
    turboq_rotate_inverse(result, rotated, k, seed);

    for (int64_t i = 0; i < k; i++) y[i] = result[i] * norm;
}

size_t quantize_tbq3_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void)imatrix;
    assert(n_per_row % QK_TBQ == 0);
    const int64_t nb_per_row = n_per_row / QK_TBQ;
    const size_t row_size = nb_per_row * sizeof(block_tbq3_0);

    for (int64_t row = 0; row < nrows; row++) {
        quantize_row_tbq3_0_ref(src + row * n_per_row, (block_tbq3_0 *)((char *)dst + row * row_size), n_per_row);
    }
    return nrows * row_size;
}

// ---------------------------------------------------------------------------
// TBQ4_0: TurboQuant 4-bit (Q_mse)
// ---------------------------------------------------------------------------

void quantize_row_tbq4_0_ref(const float * GGML_RESTRICT x, block_tbq4_0 * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TBQ == 0);
    const int64_t nb = k / QK_TBQ;

    float norm_sq = 0.0f;
    for (int64_t i = 0; i < k; i++) norm_sq += x[i] * x[i];
    float norm = sqrtf(norm_sq);
    if (norm < 1e-10f) norm = 1e-10f;

    float * unit = turboq_get_scratch(k);
    for (int64_t i = 0; i < k; i++) unit[i] = x[i] / norm;

    float * rotated = turboq_get_scratch2(k);
    uint64_t seed = turboq_seed_from_row(0);
    turboq_rotate_forward(rotated, unit, k, seed);

    float scale_up = sqrtf((float)k);
    for (int64_t b = 0; b < nb; b++) {
        memset(y[b].qs, 0, sizeof(y[b].qs));
        for (int64_t j = 0; j < QK_TBQ; j++) {
            uint8_t idx = quantize_scalar_4bit(rotated[b * QK_TBQ + j] * scale_up);
            if (j % 2 == 0) {
                y[b].qs[j / 2] = idx;
            } else {
                y[b].qs[j / 2] |= (idx << 4);
            }
        }
        y[b].d = (b == 0) ? GGML_FP32_TO_FP16(norm) : 0;
    }
}

void dequantize_row_tbq4_0(const block_tbq4_0 * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TBQ == 0);
    const int64_t nb = k / QK_TBQ;

    float norm = GGML_FP16_TO_FP32(x[0].d);
    float scale_down = 1.0f / sqrtf((float)k);

    float * rotated = turboq_get_scratch(k);
    for (int64_t b = 0; b < nb; b++) {
        for (int64_t j = 0; j < QK_TBQ; j++) {
            uint8_t idx = (j % 2 == 0) ? (x[b].qs[j / 2] & 0x0F) : ((x[b].qs[j / 2] >> 4) & 0x0F);
            rotated[b * QK_TBQ + j] = turboq_codebook_4bit[idx] * scale_down;
        }
    }

    float * result = turboq_get_scratch2(k);
    uint64_t seed = turboq_seed_from_row(0);
    turboq_rotate_inverse(result, rotated, k, seed);

    for (int64_t i = 0; i < k; i++) y[i] = result[i] * norm;
}

size_t quantize_tbq4_0(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix) {
    (void)imatrix;
    assert(n_per_row % QK_TBQ == 0);
    const int64_t nb_per_row = n_per_row / QK_TBQ;
    const size_t row_size = nb_per_row * sizeof(block_tbq4_0);

    for (int64_t row = 0; row < nrows; row++) {
        quantize_row_tbq4_0_ref(src + row * n_per_row, (block_tbq4_0 *)((char *)dst + row * row_size), n_per_row);
    }
    return nrows * row_size;
}

// ---------------------------------------------------------------------------
// vec_dot: dequantize-then-dot approach for CPU flash attention compatibility
// Uses Q8_0 (block size 32) as vec_dot_type to support all head dimensions
// ---------------------------------------------------------------------------

void ggml_vec_dot_tbq3_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    (void)nrc; (void)bs; (void)bx; (void)by;

    // Dequantize TBQ3 to float
    float * x_f = turboq_get_scratch(n);
    dequantize_row_tbq3_0((const block_tbq3_0 *)vx, x_f, n);

    // Dequantize Q8_0 to float (block size 32)
    float * y_f = turboq_get_scratch2(n);
    const block_q8_0 * y_blocks = (const block_q8_0 *)vy;
    const int64_t nb = n / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        float d = GGML_FP16_TO_FP32(y_blocks[i].d);
        for (int j = 0; j < QK8_0; j++) {
            y_f[i * QK8_0 + j] = y_blocks[i].qs[j] * d;
        }
    }

    // Dot product
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x_f[i] * y_f[i];
    }
    *s = sum;
}

void ggml_vec_dot_tbq4_0_q8_0(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    (void)nrc; (void)bs; (void)bx; (void)by;

    // Dequantize TBQ4 to float
    float * x_f = turboq_get_scratch(n);
    dequantize_row_tbq4_0((const block_tbq4_0 *)vx, x_f, n);

    // Dequantize Q8_0 to float (block size 32)
    float * y_f = turboq_get_scratch2(n);
    const block_q8_0 * y_blocks = (const block_q8_0 *)vy;
    const int64_t nb = n / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        float d = GGML_FP16_TO_FP32(y_blocks[i].d);
        for (int j = 0; j < QK8_0; j++) {
            y_f[i * QK8_0 + j] = y_blocks[i].qs[j] * d;
        }
    }

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += x_f[i] * y_f[i];
    }
    *s = sum;
}
