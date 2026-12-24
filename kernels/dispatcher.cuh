#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <stdexcept>

#include "../utilities/M_Utility.hpp"
#include "dense_kernels.cuh"
#include "sparse_kernels.cuh"

//Kernel types
enum class kernel_Type {
    NAIVE,
    SHARED,
    ROW_SPLITTING,
    MERGE_BASED
};

//Dense kernel launcher (2D & 3D)
inline void kernel_Launcher(kernel_Type type, int tile_size, const float* MatA, const float* MatB, float* MatC,
                            int r, int h, int k, int batch_dim) {
    dim3 block(tile_size, tile_size, 1);
    dim3 grid((k + tile_size - 1) / tile_size, (r + tile_size - 1) / tile_size, (batch_dim > 1) ? batch_dim : 1);

    if (type == kernel_Type::NAIVE) {
        if (batch_dim <= 1) mul_MatrixNaive_2D<<<grid, block>>>(MatA, MatB, MatC, r, h, k);
        else                mul_MatrixNaive_3D<<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
    } else if (type == kernel_Type::SHARED) {
        if (tile_size == 16) {
            if (batch_dim <= 1) mul_MatrixShared_2D<16><<<grid, block>>>(MatA, MatB, MatC, r, h, k);
            else                mul_MatrixShared_3D<16><<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
        } else if (tile_size == 32) {
            if (batch_dim <= 1) mul_MatrixShared_2D<32><<<grid, block>>>(MatA, MatB, MatC, r, h, k);
            else                mul_MatrixShared_3D<32><<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
        } else {
            throw std::invalid_argument("Only supported tile_size: 16, 32");
        }
    } else {
        throw std::invalid_argument("Unsupported dense kernel type");
    }
    CHECK(cudaGetLastError());
}

//Sparse kernel launcher 
inline void kernel_Launcher(kernel_Type type, int nz_per_block, const int* row_ptr, const int* col_idx,
                            const float* values, const float* MatB, float* MatC, int* tile_start_row,
                            int r, int k, int nnz) {
    if (type == kernel_Type::ROW_SPLITTING) {
        dim3 block(256, 1);
        dim3 grid((r + 7) / 8, (k + 31) / 32);
        mul_SparseMatrix_RowSplitting_2D<<<grid, block>>>(row_ptr, col_idx, values, MatB, MatC, r, k);
    } else if (type == kernel_Type::MERGE_BASED) {
        int num_tiles = (nnz + nz_per_block - 1) / nz_per_block;
        CHECK(cudaMemset(MatC, 0, static_cast<size_t>(r) * k * sizeof(float)));

        dim3 gridP((num_tiles + 256) / 256);
        dim3 gridC(num_tiles, (k + 31) / 32);

        if (nz_per_block == 128) {
            mul_SparseMatrix_MergePartition_2D<128><<<gridP, 256>>>(row_ptr, tile_start_row, r, nnz, num_tiles);
            mul_SparseMatrix_MergeCompute_2D<128><<<gridC, 32>>>(row_ptr, col_idx, values, tile_start_row, MatB, MatC, r, k, nnz);
        } else if (nz_per_block == 256) {
            mul_SparseMatrix_MergePartition_2D<256><<<gridP, 256>>>(row_ptr, tile_start_row, r, nnz, num_tiles);
            mul_SparseMatrix_MergeCompute_2D<256><<<gridC, 32>>>(row_ptr, col_idx, values, tile_start_row, MatB, MatC, r, k, nnz);
        } else {
            throw std::invalid_argument("Only supported nz_per_block: 128, 256");
        }
    } else {
        throw std::invalid_argument("Unsupported sparse kernel type");
    }
    CHECK(cudaGetLastError());
}

// cuSPARSE kernel launcher
inline void cusparse_Launcher(cusparseHandle_t handle, cusparseSpMatDescr_t matA,
                              cusparseDnMatDescr_t matB, cusparseDnMatDescr_t matC, void* dBuffer) {
    float alpha = 1.0f;
    float beta  = 0.0f;
    CHECK_CUSPARSE(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer));
}

//cuBLAS kernel launcher
inline void cublas_Launcher(cublasHandle_t handle, float* MatA, float* MatB, float* MatC, int r, int h, int k, int batch_dim) {
    float alpha = 1.0f;
    float beta  = 0.0f;

    if (batch_dim <= 1) {
        CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, k, r, h, &alpha, MatB, k, MatA, h, &beta, MatC, k));
    } else {
        CHECK_CUBLAS(cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, k, r, h, &alpha, MatB, k, (long long)h * k, MatA, h, (long long)r * h, &beta, MatC, k, (long long)r * k, batch_dim));
    }
}

//Dispatcher
inline void dispatcher(const float* MatA, const float* MatB, float* MatC, int r, int h, int k, int batch_dim) {
    size_t LARGE_THRESHOLD = size_t(256) * 256 * 256;
    size_t total_ops = static_cast<size_t>(batch_dim) * r * h * k;

    if (total_ops < LARGE_THRESHOLD) {
        kernel_Launcher(kernel_Type::SHARED, 16, MatA, MatB, MatC, r, h, k, batch_dim);
    } else {
        kernel_Launcher(kernel_Type::SHARED, 32, MatA, MatB, MatC, r, h, k, batch_dim);
    }
}

inline void dispatcher(const int* row_ptr, const int* col_idx, const float* values,
                       const float* MatB, float* MatC, int* tile_start_row, int r, int k, int nnz) {
    if (static_cast<float>(nnz) / static_cast<float>(r) <= 32.0f) {
        kernel_Launcher(kernel_Type::ROW_SPLITTING, 0, row_ptr, col_idx, values, MatB, MatC, nullptr, r, k, nnz);
    } else {
        kernel_Launcher(kernel_Type::MERGE_BASED, 256, row_ptr, col_idx, values, MatB, MatC, tile_start_row, r, k, nnz);
    }
}
