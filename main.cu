#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "utilities/Matrix.h"
#include "utilities/Sparse_Matrix.h"
#include "utilities/mat_creator.hpp"
#include "utilities/M_Utility.hpp"
#include "kernels/dense_kernels.cuh"
#include "kernels/sparse_kernels.cuh"
#include "tests.cuh"


//Function to check CUDA errors
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

//Kernel types
enum class kernel_Type {
    NAIVE,
    SHARED,
    CUBLAS,
    ROW_SPLITTING,
    MERGE_BASED,
    CUSPARSE
};

//Dense kernel launcher (2D & 3D)
void kernel_Launcher(kernel_Type type, int tile_size, const float* MatA, const float* MatB, float* MatC,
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
void kernel_Launcher(kernel_Type type, int nz_per_block, const int* row_ptr, const int* col_idx,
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
void cusparse_Launcher(cusparseHandle_t handle, cusparseSpMatDescr_t matA,
                       cusparseDnMatDescr_t matB, cusparseDnMatDescr_t matC, void* dBuffer) {
    float alpha = 1.0f;
    float beta  = 0.0f;
    cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                 &alpha, matA, matB, &beta, matC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, dBuffer);
    CHECK(cudaGetLastError());
}

//cuBLAS kernel launcher
void cublas_Launcher(cublasHandle_t handle, float* MatA, float* MatB, float* MatC, int r, int h, int k, int batch_dim) {
    float alpha = 1.0f;
    float beta  = 0.0f;

    if (batch_dim <= 1) {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, k, r, h, &alpha, MatB, k, MatA, h, &beta, MatC, k);
    } else {
        cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, k, r, h, &alpha, MatB, k, (long long)h * k, MatA, h, (long long)r * h, &beta, MatC, k, (long long)r * k, batch_dim);
    }
    CHECK(cudaGetLastError());
}

//Dispatcher
void dispatcher(const float* MatA, const float* MatB, float* MatC, int r, int h, int k, int batch_dim,
                float sparsity = 0.0f, const int* row_ptr = nullptr, const int* col_idx = nullptr,
                const float* values = nullptr, int* tile_start_row = nullptr, int nnz = 0) {
    if (batch_dim <= 1 && sparsity >= 0.90f && row_ptr != nullptr && nnz > 0) {
        if (static_cast<float>(nnz) / static_cast<float>(r) <= 32.0f) {
            kernel_Launcher(kernel_Type::ROW_SPLITTING, 0, row_ptr, col_idx, values, MatB, MatC, nullptr, r, k, nnz);
        } else {
            kernel_Launcher(kernel_Type::MERGE_BASED, 256, row_ptr, col_idx, values, MatB, MatC, tile_start_row, r, k, nnz);
        }
        return;
    }
    size_t TINY_THRESHOLD  = size_t(64)  * 64  * 64;
    size_t LARGE_THRESHOLD = size_t(256) * 256 * 256;
    size_t total_ops = static_cast<size_t>(batch_dim) * r * h * k;

    if (total_ops < TINY_THRESHOLD) {
        kernel_Launcher(kernel_Type::NAIVE,  16, MatA, MatB, MatC, r, h, k, batch_dim);
    } else if (total_ops < LARGE_THRESHOLD) {
        kernel_Launcher(kernel_Type::SHARED, 16, MatA, MatB, MatC, r, h, k, batch_dim);
    } else {
        kernel_Launcher(kernel_Type::SHARED, 32, MatA, MatB, MatC, r, h, k, batch_dim);
    }
}


//main
int main() {
    srand(42);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU attiva: " << prop.name << "\n";

    cublasHandle_t handle;
    cublasCreate(&handle);

    cusparseHandle_t cusparse_handle;
    cusparseCreate(&cusparse_handle);

    //2D small dense quadratic matrices
    Matrix<float> A_small = matrix_Gen_Float(32, 32);
    Matrix<float> B_small = matrix_Gen_Float(32, 32);
    run_Test(handle, A_small, B_small, 1);

    //2D medium dense quadratic matrices
    Matrix<float> A_med = matrix_Gen_Float(128, 128);
    Matrix<float> B_med = matrix_Gen_Float(128, 128);
    run_Test(handle, A_med, B_med, 1);

    //2D big dense quadratic matrices
    Matrix<float> A_large = matrix_Gen_Float(1024, 1024);
    Matrix<float> B_large = matrix_Gen_Float(1024, 1024);
    run_Test(handle, A_large, B_large, 1);

    //2D small dense non quadratic matrices
    Matrix<float> A_rect = matrix_Gen_Float(300, 450);
    Matrix<float> B_rect = matrix_Gen_Float(450, 200);
    run_Test(handle, A_rect, B_rect, 1);

    //3D dense test
    int batch = 8;
    Matrix<float> A_batch = matrix_Gen_Float(static_cast<size_t>(batch) * 128, 128);
    Matrix<float> B_batch = matrix_Gen_Float(static_cast<size_t>(batch) * 128, 128);
    run_Test(handle, A_batch, B_batch, batch);

    //Big matrices (stress testing my kernels)
    Matrix<float> A_stress = matrix_Gen_Float(1024, 4096);
    Matrix<float> B_stress = matrix_Gen_Float(4096, 1024);
    run_Test(handle, A_stress, B_stress, 1);

    //Big batches (stress testing my kernels)
    int heavy_batch = 64;
    Matrix<float> A_heavy_batch = matrix_Gen_Float(static_cast<size_t>(heavy_batch) * 256, 256);
    Matrix<float> B_heavy_batch = matrix_Gen_Float(static_cast<size_t>(heavy_batch) * 256, 256);
    run_Test(handle, A_heavy_batch, B_heavy_batch, heavy_batch);

    //2D sparse high sparsity (dispatcher -> Row-Splitting)
    Matrix<float> A_sp99 = sparse_Matrix_Gen_Float(1024, 1024, 0.99f);
    Matrix<float> B_sp99 = matrix_Gen_Float(1024, 1024);
    run_Sparse_Test(handle, cusparse_handle, A_sp99, B_sp99, 0.99f);

    //2D sparse medium sparsity (dispatcher -> Merge-Based)
    Matrix<float> A_sp95 = sparse_Matrix_Gen_Float(1024, 1024, 0.95f);
    Matrix<float> B_sp95 = matrix_Gen_Float(1024, 1024);
    run_Sparse_Test(handle, cusparse_handle, A_sp95, B_sp95, 0.95f);

    //2D sparse non quadratic matrices
    Matrix<float> A_sp_rect = sparse_Matrix_Gen_Float(512, 1024, 0.97f);
    Matrix<float> B_sp_rect = matrix_Gen_Float(1024, 512);
    run_Sparse_Test(handle, cusparse_handle, A_sp_rect, B_sp_rect, 0.97f);

    //2D sparse below threshold (dispatcher -> Dense fallback)
    Matrix<float> A_sp80 = sparse_Matrix_Gen_Float(1024, 1024, 0.80f);
    Matrix<float> B_sp80 = matrix_Gen_Float(1024, 1024);
    run_Sparse_Test(handle, cusparse_handle, A_sp80, B_sp80, 0.80f);

    //Big sparse matrices (stress testing sparse kernels)
    Matrix<float> A_sp_stress = sparse_Matrix_Gen_Float(2048, 2048, 0.98f);
    Matrix<float> B_sp_stress = matrix_Gen_Float(2048, 2048);
    run_Sparse_Test(handle, cusparse_handle, A_sp_stress, B_sp_stress, 0.98f);

    cusparseDestroy(cusparse_handle);
    cublasDestroy(handle);
    return 0;
}