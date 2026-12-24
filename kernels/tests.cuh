#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <iostream>
#include <iomanip>
#include <vector>

#include "../utilities/Matrix.h"
#include "../utilities/Sparse_Matrix.h"
#include "../utilities/M_Utility.hpp"
#include "dispatcher.cuh"

template <typename LaunchFunc>
inline void handle_Run(const char* name, float* d_MatC, Matrix<float>& h_MatC, Matrix<float>& h_Ref, bool verify, LaunchFunc launch) {
    size_t bytesC = h_MatC.data.size() * sizeof(float);
    CHECK(cudaMemset(d_MatC, 0, bytesC));
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaMemset(d_MatC, 0, bytesC));
    double t_start = cpuSecond();
    launch();
    CHECK(cudaDeviceSynchronize());
    double ms = correct_Time(t_start);
    std::cout << std::left << std::setw(16) << name
              << std::right << std::setw(9) << std::fixed << std::setprecision(4) << ms << " ms  ";
    if (verify) {
        CHECK(cudaMemcpy(h_MatC.data.data(), d_MatC, bytesC, cudaMemcpyDeviceToHost));
        checkResult(h_Ref.data.data(), h_MatC.data.data(), static_cast<int>(h_MatC.data.size()));
    } else {
        std::cout << "\n";
    }
}

// Dense Test (2D & 3D)
inline void run_Test(cublasHandle_t handle, Matrix<float>& h_MatA, Matrix<float>& h_MatB, int batch_dim) {
    int r = static_cast<int>(h_MatA.rows) / batch_dim;
    int h = static_cast<int>(h_MatA.cols);
    int k = static_cast<int>(h_MatB.cols);

    std::cout << "\n=== TEST A(" << r << "x" << h << ") * B(" << h << "x" << k << ") | batch=" << batch_dim << " ===\n";

    // Host output buffers
    Matrix<float> h_MatC(static_cast<size_t>(batch_dim) * r, k);
    Matrix<float> h_Ref(static_cast<size_t>(batch_dim) * r, k);

    size_t bytesA = h_MatA.data.size() * sizeof(float);
    size_t bytesB = h_MatB.data.size() * sizeof(float);
    size_t bytesC = h_MatC.data.size() * sizeof(float);

    float *MatA = nullptr, *MatB = nullptr, *MatC = nullptr;
    CHECK(cudaMalloc(&MatA, bytesA));
    CHECK(cudaMalloc(&MatB, bytesB));
    CHECK(cudaMalloc(&MatC, bytesC));
    CHECK(cudaMemcpy(MatA, h_MatA.data.data(), bytesA, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(MatB, h_MatB.data.data(), bytesB, cudaMemcpyHostToDevice));

    // CPU reference (simulating also batches of matrices)
    double t0 = cpuSecond();
    if (batch_dim == 1) {
        h_Ref = h_MatA * h_MatB;
    } else {
        for (int b = 0; b < batch_dim; ++b) {
            std::vector<float> subA(h_MatA.data.begin() + b * r * h, h_MatA.data.begin() + (b + 1) * r * h);
            std::vector<float> subB(h_MatB.data.begin() + b * h * k, h_MatB.data.begin() + (b + 1) * h * k);
            Matrix<float> res = Matrix<float>(r, h, subA) * Matrix<float>(h, k, subB);
            std::copy(res.data.begin(), res.data.end(), h_Ref.data.begin() + b * r * k);
        }
    }
    std::cout << std::left << std::setw(16) << "CPU:" << std::right << std::setw(9)
              << std::fixed << std::setprecision(4) << correct_Time(t0) << " ms\n";

    // GPU execution
    handle_Run("Naive:",      MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::NAIVE,  16, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Shared 16:",  MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::SHARED, 16, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Shared 32:",  MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::SHARED, 32, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("cuBLAS:",     MatC, h_MatC, h_Ref, true, [&]() { cublas_Launcher(handle, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Dispatcher:", MatC, h_MatC, h_Ref, true, [&]() { dispatcher(MatA, MatB, MatC, r, h, k, batch_dim); });

    CHECK(cudaFree(MatA));
    CHECK(cudaFree(MatB));
    CHECK(cudaFree(MatC));
}

// Sparse Test (2D only: Sparse A * Dense B)
inline void run_Sparse_Test(cublasHandle_t cublas_handle, cusparseHandle_t cusparse_handle,
                            Matrix<float>& h_MatA, Matrix<float>& h_MatB, float sparsity_label) {
    int r = static_cast<int>(h_MatA.rows);
    int h = static_cast<int>(h_MatA.cols);
    int k = static_cast<int>(h_MatB.cols);

    SparseMatrixCSR<float> csr(h_MatA);
    int nnz = static_cast<int>(csr.nnz);

    std::cout << "\n=== SPARSE TEST A(" << r << "x" << h << ") * B(" << h << "x" << k
              << ") | sparsity=" << static_cast<int>(sparsity_label * 100) << "% | nnz=" << nnz << " ===\n";

    Matrix<float> h_MatC(r, k);

    // CPU reference (sparse x dense)
    double t0 = cpuSecond();
    Matrix<float> h_Ref = csr.multiply_Dense(h_MatB);
    std::cout << std::left << std::setw(16) << "CPU (CSR):" << std::right << std::setw(9)
              << std::fixed << std::setprecision(4) << correct_Time(t0) << " ms\n";

    // GPU allocations (Dense A/B/C + CSR)
    float *MatA, *MatB, *MatC, *d_val;
    int *d_rp, *d_ci, *d_tiles;
    CHECK(cudaMalloc(&MatA,    h_MatA.data.size() * sizeof(float)));
    CHECK(cudaMalloc(&MatB,    h_MatB.data.size() * sizeof(float)));
    CHECK(cudaMalloc(&MatC,    h_MatC.data.size() * sizeof(float)));
    CHECK(cudaMalloc(&d_rp,    csr.row_ptr.size() * sizeof(int)));
    CHECK(cudaMalloc(&d_ci,    csr.col_idx.size() * sizeof(int)));
    CHECK(cudaMalloc(&d_val,   csr.values.size()  * sizeof(float)));
    CHECK(cudaMalloc(&d_tiles, ((nnz + 127) / 128 + 1) * sizeof(int))); // fits both 128 and 256

    CHECK(cudaMemcpy(MatA,  h_MatA.data.data(), h_MatA.data.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(MatB,  h_MatB.data.data(), h_MatB.data.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rp,  csr.row_ptr.data(), csr.row_ptr.size() * sizeof(int),   cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_ci,  csr.col_idx.data(), csr.col_idx.size() * sizeof(int),   cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_val, csr.values.data(),  csr.values.size()  * sizeof(float), cudaMemcpyHostToDevice));

    // cuSPARSE descriptors & workspace
    cusparseSpMatDescr_t matA_sp;
    cusparseDnMatDescr_t matB_dn, matC_dn;
    CHECK_CUSPARSE(cusparseCreateCsr(&matA_sp, r, h, nnz, d_rp, d_ci, d_val,
                                     CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matB_dn, h, k, k, MatB, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CHECK_CUSPARSE(cusparseCreateDnMat(&matC_dn, r, k, k, MatC, CUDA_R_32F, CUSPARSE_ORDER_ROW));

    float alpha = 1.0f, beta = 0.0f;
    size_t bufferSize = 0;
    void* dBuffer = nullptr;
    CHECK_CUSPARSE(cusparseSpMM_bufferSize(cusparse_handle, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                           &alpha, matA_sp, matB_dn, &beta, matC_dn, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &bufferSize));
    if (bufferSize > 0) CHECK(cudaMalloc(&dBuffer, bufferSize));

    // Benchmarks
    handle_Run("Shared 32:",     MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::SHARED,        32,  MatA, MatB, MatC, r, h, k, 1); });
    handle_Run("cuBLAS:",        MatC, h_MatC, h_Ref, true, [&]() { cublas_Launcher(cublas_handle, MatA, MatB, MatC, r, h, k, 1); });
    handle_Run("Row-Splitting:", MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::ROW_SPLITTING, 0,   d_rp, d_ci, d_val, MatB, MatC, nullptr, r, k, nnz); });
    handle_Run("Merge 128:",     MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::MERGE_BASED,   128, d_rp, d_ci, d_val, MatB, MatC, d_tiles, r, k, nnz); });
    handle_Run("Merge 256:",     MatC, h_MatC, h_Ref, true, [&]() { kernel_Launcher(kernel_Type::MERGE_BASED,   256, d_rp, d_ci, d_val, MatB, MatC, d_tiles, r, k, nnz); });
    handle_Run("cuSPARSE:",      MatC, h_MatC, h_Ref, true, [&]() { cusparse_Launcher(cusparse_handle, matA_sp, matB_dn, matC_dn, dBuffer); });
    handle_Run("Dispatcher:",    MatC, h_MatC, h_Ref, true, [&]() { dispatcher(d_rp, d_ci, d_val, MatB, MatC, d_tiles, r, k, nnz); });

    // Cleanup
    if (dBuffer) CHECK(cudaFree(dBuffer));
    CHECK_CUSPARSE(cusparseDestroySpMat(matA_sp));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matB_dn));
    CHECK_CUSPARSE(cusparseDestroyDnMat(matC_dn));
    CHECK(cudaFree(MatA));  CHECK(cudaFree(MatB)); CHECK(cudaFree(MatC));
    CHECK(cudaFree(d_rp));  CHECK(cudaFree(d_ci)); CHECK(cudaFree(d_val)); CHECK(cudaFree(d_tiles));
}
