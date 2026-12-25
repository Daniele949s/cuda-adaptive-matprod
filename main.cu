#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <iostream>
#include <cstdlib>

#include "utilities/Matrix.h"
#include "utilities/Sparse_Matrix.h"
#include "utilities/mat_creator.hpp"
#include "utilities/M_Utility.hpp"
#include "kernels/dispatcher.cuh"
#include "kernels/tests.cuh"

//main
int main() {
    srand(42);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU attiva: " << prop.name << "\n";

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

    cusparseHandle_t cusparse_handle;
    CHECK_CUSPARSE(cusparseCreate(&cusparse_handle));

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

    //2D uniform sparse sweep on 1024x1024 (Shared 32 vs Row-Splitting crossover)
    for (float sp : {0.50f, 0.70f, 0.80f, 0.90f, 0.95f, 0.98f, 0.99f}) {
        Matrix<float> A_sp = sparse_Matrix_Gen_Float(1024, 1024, sp);
        Matrix<float> B_sp = matrix_Gen_Float(1024, 1024);
        run_Sparse_Test(handle, cusparse_handle, A_sp, B_sp, sp);
    }

    //2D sparse non quadratic matrices
    Matrix<float> A_sp_rect = sparse_Matrix_Gen_Float(512, 1024, 0.97f);
    Matrix<float> B_sp_rect = matrix_Gen_Float(1024, 512);
    run_Sparse_Test(handle, cusparse_handle, A_sp_rect, B_sp_rect, 0.97f);

    //Big sparse matrices (stress testing sparse kernels)
    Matrix<float> A_sp_stress = sparse_Matrix_Gen_Float(2048, 2048, 0.98f);
    Matrix<float> B_sp_stress = matrix_Gen_Float(2048, 2048);
    run_Sparse_Test(handle, cusparse_handle, A_sp_stress, B_sp_stress, 0.98f);

    //2D skewed sparse matrices (dispatcher -> Merge-Based)
    Matrix<float> A_skew_1024 = skewed_Sparse_Matrix_Gen_Float(1024, 1024, 0.02f, 0.60f, 0.002f);
    Matrix<float> B_skew_1024 = matrix_Gen_Float(1024, 1024);
    run_Sparse_Test(handle, cusparse_handle, A_skew_1024, B_skew_1024, SparseMatrixCSR<float>::getSparsity(A_skew_1024));

    Matrix<float> A_skew_2048 = skewed_Sparse_Matrix_Gen_Float(2048, 2048, 0.02f, 0.60f, 0.002f);
    Matrix<float> B_skew_2048 = matrix_Gen_Float(2048, 2048);
    run_Sparse_Test(handle, cusparse_handle, A_skew_2048, B_skew_2048, SparseMatrixCSR<float>::getSparsity(A_skew_2048));

    CHECK_CUSPARSE(cusparseDestroy(cusparse_handle));
    CHECK_CUBLAS(cublasDestroy(handle));
    return 0;
}
