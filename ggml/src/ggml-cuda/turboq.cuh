#pragma once

#include "common.cuh"

void ggml_cuda_op_set_rows_tbq3_0(
    const float * src0_d, const void * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    bool src1_i64,
    cudaStream_t stream);

void ggml_cuda_op_set_rows_tbq4_0(
    const float * src0_d, const void * src1_d, void * dst_d,
    int64_t ne00, int64_t ne01, int64_t ne02, int64_t ne03,
    size_t nb01, size_t nb02, size_t nb03,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1, size_t nb2, size_t nb3,
    bool src1_i64,
    cudaStream_t stream);

void dequantize_row_tbq3_0_cuda(const void * vx, float * y, int64_t nels, cudaStream_t stream);
void dequantize_row_tbq4_0_cuda(const void * vx, float * y, int64_t nels, cudaStream_t stream);
