// TurboQuant CUDA kernels
// Implements row-level quantization/dequantization with rotation matrix support
// Reference: "TurboQuant" (arXiv 2504.19874)

#include "turboq.cuh"
#include "common.cuh"

#include <math.h>
#include <mutex>
#include <unordered_map>

// ---------------------------------------------------------------------------
// Codebook tables (must match ggml-turboq-tables.h)
// ---------------------------------------------------------------------------

static __constant__ float c_codebook_3bit[8] = {
    -2.1520f, -1.3440f, -0.7560f, -0.2451f,
     0.2451f,  0.7560f,  1.3440f,  2.1520f,
};

static __constant__ float c_codebook_4bit[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

static __constant__ float c_boundaries_3bit[7] = {
    -1.7480f, -1.0500f, -0.5006f, 0.0000f,
     0.5006f,  1.0500f,  1.7480f,
};

static __constant__ float c_boundaries_4bit[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.0993f,
    -0.7996f, -0.5225f, -0.2583f,  0.0000f,
     0.2583f,  0.5225f,  0.7996f,  1.0993f,
     1.4371f,  1.8435f,  2.4008f,
};

// ---------------------------------------------------------------------------
// Rotation matrix cache on device
// ---------------------------------------------------------------------------

struct RotationMatrixCache {
    std::mutex mtx;
    std::unordered_map<int64_t, float*> matrices;

    ~RotationMatrixCache() {
        for (auto & p : matrices) {
            cudaFree(p.second);
        }
    }

    float * get(int64_t d);
};

// splitmix64 - must match CPU implementation exactly
static inline uint64_t splitmix64_next(uint64_t * state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void turboq_generate_gaussian_host(float * out, int64_t n, uint64_t seed) {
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

static void turboq_householder_qr_host(float * A, float * Q_out, int64_t d) {
    float * tau    = new float[d];
    float * r_sign = new float[d];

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
        r_sign[k] = -sign_alpha;

        float vtv = u1 * u1 + (norm_sq - alpha * alpha);
        if (vtv < 1e-30f) { tau[k] = 0.0f; continue; }
        tau[k] = 2.0f / vtv;
        A[k + k * d] = u1;

        for (int64_t j = k + 1; j < d; j++) {
            float dot = u1 * A[k + j * d];
            for (int64_t i = k + 1; i < d; i++) dot += A[i + k * d] * A[i + j * d];
            dot *= tau[k];
            A[k + j * d] -= dot * u1;
            for (int64_t i = k + 1; i < d; i++) A[i + j * d] -= dot * A[i + k * d];
        }
    }

    memset(Q_out, 0, d * d * sizeof(float));
    for (int64_t i = 0; i < d; i++) Q_out[i + i * d] = 1.0f;

    for (int64_t k = d - 1; k >= 0; k--) {
        if (tau[k] == 0.0f) continue;
        float u1_val = A[k + k * d];
        for (int64_t j = 0; j < d; j++) {
            float dot = u1_val * Q_out[k + j * d];
            for (int64_t i = k + 1; i < d; i++) dot += A[i + k * d] * Q_out[i + j * d];
            dot *= tau[k];
            Q_out[k + j * d] -= dot * u1_val;
            for (int64_t i = k + 1; i < d; i++) Q_out[i + j * d] -= dot * A[i + k * d];
        }
    }

    for (int64_t j = 0; j < d; j++) {
        if (r_sign[j] < 0.0f) {
            for (int64_t i = 0; i < d; i++) Q_out[i + j * d] = -Q_out[i + j * d];
        }
    }

    delete[] tau;
    delete[] r_sign;
}

float * RotationMatrixCache::get(int64_t d) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = matrices.find(d);
    if (it != matrices.end()) return it->second;

    const uint64_t seed = 0x517cc1b727220a95ULL;
    float * A = new float[d * d];
    float * Q = new float[d * d];
    turboq_generate_gaussian_host(A, d * d, seed);
    turboq_householder_qr_host(A, Q, d);
    delete[] A;

    float * d_Q = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, d * d * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_Q, Q, d * d * sizeof(float), cudaMemcpyHostToDevice));
    delete[] Q;

    matrices[d] = d_Q;
    return d_Q;
}

static RotationMatrixCache & get_rotation_cache() {
    static RotationMatrixCache cache;
    return cache;
}

// ---------------------------------------------------------------------------
// Helper: parallel norm reduction
// smem layout: [d floats for data] [num_warps floats for reduction]
// ---------------------------------------------------------------------------

static __device__ float turboq_compute_norm(const float * s_x, float * s_scratch, int d, int tid) {
    float val_sq = (tid < d) ? s_x[tid] * s_x[tid] : 0.0f;

    // Warp-level reduction
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val_sq += __shfl_down_sync(0xffffffff, val_sq, offset);
    }

    int warp_id = tid / warpSize;
    int lane_id = tid % warpSize;
    if (lane_id == 0) s_scratch[warp_id] = val_sq;
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        int n_warps = (d + warpSize - 1) / warpSize;
        for (int w = 0; w < n_warps; w++) total += s_scratch[w];
        float norm = sqrtf(total);
        if (norm < 1e-10f) norm = 1e-10f;
        s_scratch[0] = norm;
    }
    __syncthreads();
    return s_scratch[0];
}

// ---------------------------------------------------------------------------
// Helper: rotate row using Q matrix
// ---------------------------------------------------------------------------

static __device__ float turboq_rotate_elem(const float * s_x, const float * Q_mat, float norm, int d, int tid) {
    float rotated = 0.0f;
    for (int j = 0; j < d; j++) {
        rotated += Q_mat[tid + j * d] * (s_x[j] / norm);
    }
    return rotated;
}

// ---------------------------------------------------------------------------
// TBQ3_0 quantize kernel
// One thread block per row. blockDim.x >= d (head_dim).
// Shared memory: [d floats (data)] [d uint8 (indices)] [8 floats (scratch)]
// ---------------------------------------------------------------------------

template <typename idx_t>
static __global__ void k_quantize_tbq3_0(
    const float * __restrict__ src0,
    const idx_t * __restrict__ src1,
    char * __restrict__ dst,
    const float * __restrict__ Q_mat,
    const int64_t ne00,
    const int64_t ne01,
    const int64_t ne02,
    const int64_t ne03,
    const int64_t nb01,
    const int64_t nb02,
    const int64_t nb03,
    const int64_t nb10,
    const int64_t nb11,
    const int64_t nb12,
    const int64_t nb1,
    const int64_t nb2,
    const int64_t nb3) {

    const int64_t row_idx = blockIdx.x;
    const int d = (int)ne00;
    const int tid = threadIdx.x;

    if (tid >= d) return;

    // Decode row index
    const int64_t i01 = row_idx % ne01;
    const int64_t i02 = (row_idx / ne01) % ne02;
    const int64_t i03 = row_idx / (ne01 * ne02);

    const float * src_row = (const float *)((const char *)src0 + i01 * nb01 + i02 * nb02 + i03 * nb03);
    const idx_t dst_row_idx = *(const idx_t *)((const char *)src1 + i01 * nb10 + i02 * nb11 + i03 * nb12);
    char * dst_row = dst + dst_row_idx * nb1 + i02 * nb2 + i03 * nb3;

    // Shared memory layout: [d floats] [8 floats scratch]
    extern __shared__ char smem_raw[];
    float * s_x = (float *)smem_raw;
    float * s_scratch = s_x + d;

    // Load data
    s_x[tid] = src_row[tid];
    __syncthreads();

    // Compute norm
    float norm = turboq_compute_norm(s_x, s_scratch, d, tid);

    // Rotate and quantize
    float rotated = turboq_rotate_elem(s_x, Q_mat, norm, d, tid);
    float scale_up = sqrtf((float)d);
    float scaled = rotated * scale_up;

    // Scalar quantize to 3-bit index
    uint8_t idx = 0;
    for (int i = 0; i < 7; i++) {
        if (scaled >= c_boundaries_3bit[i]) idx = i + 1;
    }

    // Store index in shared memory (reuse s_x area as bytes)
    __syncthreads();
    uint8_t * s_indices = (uint8_t *)smem_raw;
    s_indices[tid] = idx;
    __syncthreads();

    // Pack 3-bit indices into output blocks
    // Each group of 8 indices packs into 3 bytes
    // Only threads 0..n_groups-1 do packing (one thread per group of 8)
    const int n_groups = d / 8;
    if (tid < n_groups) {
        const int block_idx = (tid * 8) / QK_TBQ;
        const int group_in_block = ((tid * 8) % QK_TBQ) / 8;
        const int base = tid * 8;

        uint32_t bits = 0;
        for (int j = 0; j < 8; j++) {
            bits |= ((uint32_t)(s_indices[base + j] & 0x7)) << (j * 3);
        }

        block_tbq3_0 * blk = (block_tbq3_0 *)dst_row + block_idx;
        int byte_off = group_in_block * 3;
        blk->qs[byte_off + 0] = (uint8_t)(bits & 0xFF);
        blk->qs[byte_off + 1] = (uint8_t)((bits >> 8) & 0xFF);
        blk->qs[byte_off + 2] = (uint8_t)((bits >> 16) & 0xFF);
    }

    // Store norm in block 0, zero in others
    const int blocks_per_row = d / QK_TBQ;
    if (tid < blocks_per_row) {
        block_tbq3_0 * blk = (block_tbq3_0 *)dst_row + tid;
        blk->d = (tid == 0) ? __float2half(norm) : __float2half(0.0f);
    }
}

// ---------------------------------------------------------------------------
// TBQ4_0 quantize kernel
// ---------------------------------------------------------------------------

template <typename idx_t>
static __global__ void k_quantize_tbq4_0(
    const float * __restrict__ src0,
    const idx_t * __restrict__ src1,
    char * __restrict__ dst,
    const float * __restrict__ Q_mat,
    const int64_t ne00,
    const int64_t ne01,
    const int64_t ne02,
    const int64_t ne03,
    const int64_t nb01,
    const int64_t nb02,
    const int64_t nb03,
    const int64_t nb10,
    const int64_t nb11,
    const int64_t nb12,
    const int64_t nb1,
    const int64_t nb2,
    const int64_t nb3) {

    const int64_t row_idx = blockIdx.x;
    const int d = (int)ne00;
    const int tid = threadIdx.x;

    if (tid >= d) return;

    const int64_t i01 = row_idx % ne01;
    const int64_t i02 = (row_idx / ne01) % ne02;
    const int64_t i03 = row_idx / (ne01 * ne02);

    const float * src_row = (const float *)((const char *)src0 + i01 * nb01 + i02 * nb02 + i03 * nb03);
    const idx_t dst_row_idx = *(const idx_t *)((const char *)src1 + i01 * nb10 + i02 * nb11 + i03 * nb12);
    char * dst_row = dst + dst_row_idx * nb1 + i02 * nb2 + i03 * nb3;

    extern __shared__ char smem_raw[];
    float * s_x = (float *)smem_raw;
    float * s_scratch = s_x + d;

    s_x[tid] = src_row[tid];
    __syncthreads();

    float norm = turboq_compute_norm(s_x, s_scratch, d, tid);

    float rotated = turboq_rotate_elem(s_x, Q_mat, norm, d, tid);
    float scale_up = sqrtf((float)d);
    float scaled = rotated * scale_up;

    uint8_t idx = 0;
    for (int i = 0; i < 15; i++) {
        if (scaled >= c_boundaries_4bit[i]) idx = i + 1;
    }

    // Store index in shared memory
    __syncthreads();
    uint8_t * s_indices = (uint8_t *)smem_raw;
    s_indices[tid] = idx;
    __syncthreads();

    // Pack 4-bit nibbles: thread tid/2 packs pairs
    // Even threads pack, include the odd neighbor
    if (tid % 2 == 0 && tid < d) {
        const int block_idx = tid / QK_TBQ;
        const int elem_in_block = tid % QK_TBQ;
        block_tbq4_0 * blk = (block_tbq4_0 *)dst_row + block_idx;
        uint8_t lo = s_indices[tid] & 0x0F;
        uint8_t hi = (tid + 1 < d) ? (s_indices[tid + 1] & 0x0F) : 0;
        blk->qs[elem_in_block / 2] = lo | (hi << 4);
    }

    // Store norm
    const int blocks_per_row = d / QK_TBQ;
    if (tid < blocks_per_row) {
        block_tbq4_0 * blk = (block_tbq4_0 *)dst_row + tid;
        blk->d = (tid == 0) ? __float2half(norm) : __float2half(0.0f);
    }
}

// ---------------------------------------------------------------------------
// Dequantization kernels
// ---------------------------------------------------------------------------

static __global__ void k_dequantize_tbq3_0(
    const void * __restrict__ vx,
    float * __restrict__ y,
    const float * __restrict__ Q_mat,
    const int64_t d,
    const int64_t n_rows) {

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid >= d || row >= n_rows) return;

    const int64_t nb_per_row = d / QK_TBQ;
    const block_tbq3_0 * blocks = (const block_tbq3_0 *)vx + row * nb_per_row;

    float norm = __half2float(blocks[0].d);

    // Unpack 3-bit index
    const int block_idx = tid / QK_TBQ;
    const int elem_in_block = tid % QK_TBQ;
    const int group = elem_in_block / 8;
    const int pos = elem_in_block % 8;

    const uint8_t * qs = blocks[block_idx].qs;
    uint32_t bits = (uint32_t)qs[group * 3] |
                    ((uint32_t)qs[group * 3 + 1] << 8) |
                    ((uint32_t)qs[group * 3 + 2] << 16);
    uint8_t idx = (bits >> (pos * 3)) & 0x7;

    float scale_down = 1.0f / sqrtf((float)d);
    float rotated_val = c_codebook_3bit[idx] * scale_down;

    // Shared memory for inverse rotation
    extern __shared__ float smem[];
    smem[tid] = rotated_val;
    __syncthreads();

    // Inverse rotation: result[tid] = Q^T[tid,:] . rotated = sum_i Q[i,tid*d] * rotated[i]
    float result = 0.0f;
    for (int i = 0; i < d; i++) {
        result += Q_mat[i + tid * d] * smem[i];
    }

    y[row * d + tid] = result * norm;
}

static __global__ void k_dequantize_tbq4_0(
    const void * __restrict__ vx,
    float * __restrict__ y,
    const float * __restrict__ Q_mat,
    const int64_t d,
    const int64_t n_rows) {

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid >= d || row >= n_rows) return;

    const int64_t nb_per_row = d / QK_TBQ;
    const block_tbq4_0 * blocks = (const block_tbq4_0 *)vx + row * nb_per_row;

    float norm = __half2float(blocks[0].d);

    const int block_idx = tid / QK_TBQ;
    const int elem_in_block = tid % QK_TBQ;

    uint8_t packed = blocks[block_idx].qs[elem_in_block / 2];
    uint8_t idx = (elem_in_block % 2 == 0) ? (packed & 0x0F) : ((packed >> 4) & 0x0F);

    float scale_down = 1.0f / sqrtf((float)d);
    float rotated_val = c_codebook_4bit[idx] * scale_down;

    extern __shared__ float smem[];
    smem[tid] = rotated_val;
    __syncthreads();

    float result = 0.0f;
    for (int i = 0; i < d; i++) {
        result += Q_mat[i + tid * d] * smem[i];
    }

    y[row * d + tid] = result * norm;
}

// ---------------------------------------------------------------------------
// Host dispatch functions
// ---------------------------------------------------------------------------

template <typename idx_t>
static void set_rows_tbq3_0_impl(
    const float * src0_d, const idx_t * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    cudaStream_t stream) {

    float * d_Q = get_rotation_cache().get(ne00);

    const int64_t n_rows = ne01 * ne02 * ne03;
    const int block_dim = (int)ne00;
    // shared mem: d floats for data + 8 floats for reduction scratch
    const size_t smem = (ne00 + 8) * sizeof(float);

    k_quantize_tbq3_0<idx_t><<<n_rows, block_dim, smem, stream>>>(
        src0_d, src1_d, (char *)dst_d, d_Q,
        ne00, ne01, ne02, ne03,
        nb01, nb02, nb03,
        nb10, nb11, nb12,
        nb1, nb2, nb3);
}

template <typename idx_t>
static void set_rows_tbq4_0_impl(
    const float * src0_d, const idx_t * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    cudaStream_t stream) {

    float * d_Q = get_rotation_cache().get(ne00);

    const int64_t n_rows = ne01 * ne02 * ne03;
    const int block_dim = (int)ne00;
    const size_t smem = (ne00 + 8) * sizeof(float);

    k_quantize_tbq4_0<idx_t><<<n_rows, block_dim, smem, stream>>>(
        src0_d, src1_d, (char *)dst_d, d_Q,
        ne00, ne01, ne02, ne03,
        nb01, nb02, nb03,
        nb10, nb11, nb12,
        nb1, nb2, nb3);
}

void ggml_cuda_op_set_rows_tbq3_0(
    const float * src0_d, const void * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    bool src1_i64,
    cudaStream_t stream) {

    if (src1_i64) {
        set_rows_tbq3_0_impl<int64_t>(src0_d, (const int64_t *)src1_d, dst_d,
            ne00, ne01, ne02, ne03, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    } else {
        set_rows_tbq3_0_impl<int32_t>(src0_d, (const int32_t *)src1_d, dst_d,
            ne00, ne01, ne02, ne03, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    }
}

void ggml_cuda_op_set_rows_tbq4_0(
    const float * src0_d, const void * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    bool src1_i64,
    cudaStream_t stream) {

    if (src1_i64) {
        set_rows_tbq4_0_impl<int64_t>(src0_d, (const int64_t *)src1_d, dst_d,
            ne00, ne01, ne02, ne03, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    } else {
        set_rows_tbq4_0_impl<int32_t>(src0_d, (const int32_t *)src1_d, dst_d,
            ne00, ne01, ne02, ne03, nb01, nb02, nb03, nb10, nb11, nb12, nb1, nb2, nb3, stream);
    }
}

void dequantize_row_tbq3_0_cuda(const void * vx, float * y, int64_t nels, cudaStream_t stream) {
    const int64_t d = nels;
    float * d_Q = get_rotation_cache().get(d);
    const size_t smem = d * sizeof(float);
    k_dequantize_tbq3_0<<<1, (int)d, smem, stream>>>(vx, y, d_Q, d, 1);
}

void dequantize_row_tbq4_0_cuda(const void * vx, float * y, int64_t nels, cudaStream_t stream) {
    const int64_t d = nels;
    float * d_Q = get_rotation_cache().get(d);
    const size_t smem = d * sizeof(float);
    k_dequantize_tbq4_0<<<1, (int)d, smem, stream>>>(vx, y, d_Q, d, 1);
}
