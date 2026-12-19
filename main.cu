#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#include "utilities/Matrix.h"
#include "utilities/mat_creator.hpp"
#include "utilities/M_Utility.hpp"
#include "kernels.cu"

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
enum class kernel_Type{
    NAIVE,
    SHARED,
    CUBLAS
};

//Custom kernel launcher
void kernel_Launcher(kernel_Type type, int tile_size, float* MatA, float* MatB, float* MatC, int r, int h, int k, int batch_dim) {
    //Calcolo dimensioni
    dim3 block(tile_size, tile_size, 1);
    dim3 grid((k + tile_size - 1) / tile_size, (r + tile_size - 1) / tile_size, (batch_dim > 1) ? batch_dim : 1);

    if (batch_dim <= 1) {
        //Naive
        if (type == kernel_Type::NAIVE) {
            mul_MatrixNaive_2D<<<grid, block>>>(MatA, MatB, MatC, r, h, k);
        //Shared mem
        } else if (type == kernel_Type::SHARED) {
            if (tile_size == 16) {
                mul_MatrixShared_2D<16><<<grid, block>>>(MatA, MatB, MatC, r, h, k);
            } else if (tile_size == 32) {
                mul_MatrixShared_2D<32><<<grid, block>>>(MatA, MatB, MatC, r, h, k);
            } else {
                throw std::invalid_argument("Only supported tile_size: 16, 32");
            }
        }
    } else {
        if (type == kernel_Type::NAIVE) {
            mul_MatrixNaive_3D<<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
        } else if (type == kernel_Type::SHARED){
            if (tile_size == 16) {
                mul_MatrixShared_3D<16><<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
            } else if (tile_size == 32) {
                mul_MatrixShared_3D<32><<<grid, block>>>(MatA, MatB, MatC, r, h, k, batch_dim);
            } else {
                throw std::invalid_argument("Only supported tile_size: 16, 32");
            }
        }
    }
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
void dispatcher(float* MatA, float* MatB, float* MatC, int r, int h, int k, int batch_dim) {
    size_t TINY_THRESHOLD  = size_t(64)  * 64  * 64;
    size_t LARGE_THRESHOLD = size_t(256) * 256 * 256;
    size_t total_ops = static_cast<size_t>(batch_dim) * r * h * k; 

    if (total_ops < TINY_THRESHOLD) {
        kernel_Launcher(kernel_Type::NAIVE, 16, MatA, MatB, MatC, r, h, k, batch_dim);
    } else if (total_ops < LARGE_THRESHOLD) {
        kernel_Launcher(kernel_Type::SHARED, 16, MatA, MatB, MatC, r, h, k, batch_dim);
    } else {
        kernel_Launcher(kernel_Type::SHARED, 32, MatA, MatB, MatC, r, h, k, batch_dim);
    }
}


template <typename LaunchFunc>
void handle_Run(const char* name, float* d_MatC, Matrix<float>& h_MatC, Matrix<float>& h_Ref, bool verify, LaunchFunc launch) {
    launch();
    CHECK(cudaDeviceSynchronize());
    double t_start = cpuSecond();
    launch();
    CHECK(cudaDeviceSynchronize());
    double ms = correct_Time(t_start);
    std::cout << std::left << std::setw(12) << name
              << std::right << std::setw(9) << std::fixed << std::setprecision(4) << ms << " ms  ";
    if (verify) {
        size_t bytesC = h_MatC.data.size() * sizeof(float);
        CHECK(cudaMemcpy(h_MatC.data.data(), d_MatC, bytesC, cudaMemcpyDeviceToHost));
        checkResult(h_Ref.data.data(), h_MatC.data.data(), static_cast<int>(h_MatC.data.size()));
    } else {
        std::cout << "\n";
    }
}

//Test
void run_Test(cublasHandle_t handle, Matrix<float>& h_MatA, Matrix<float>& h_MatB, int batch_dim) {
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

    //Calculus with CPU (simulating also batches of matrices)
    double t0 = cpuSecond();
    if (batch_dim == 1) {
        h_Ref = h_MatA * h_MatB;
    } else {
        //Simulating batches
        for (int b = 0; b < batch_dim; ++b) {
            std::vector<float> subA(h_MatA.data.begin() + b * r * h, h_MatA.data.begin() + (b + 1) * r * h);
            std::vector<float> subB(h_MatB.data.begin() + b * h * k, h_MatB.data.begin() + (b + 1) * h * k);
            Matrix<float> res = Matrix<float>(r, h, subA) * Matrix<float>(h, k, subB);
            std::copy(res.data.begin(), res.data.end(), h_Ref.data.begin() + b * r * k);
        }
    }
    std::cout << std::left << std::setw(12) << "CPU:" << std::right << std::setw(9)
              << std::fixed << std::setprecision(4) << correct_Time(t0) << " ms\n";

    // GPU execution
    handle_Run("Naive:",      MatC, h_MatC, h_Ref, true,  [&]() { kernel_Launcher(kernel_Type::NAIVE,  16, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Shared 16:",  MatC, h_MatC, h_Ref, true,  [&]() { kernel_Launcher(kernel_Type::SHARED, 16, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Shared 32:",  MatC, h_MatC, h_Ref, true,  [&]() { kernel_Launcher(kernel_Type::SHARED, 32, MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("Dispatcher:", MatC, h_MatC, h_Ref, true,  [&]() { dispatcher(MatA, MatB, MatC, r, h, k, batch_dim); });
    handle_Run("cuBLAS:",     MatC, h_MatC, h_Ref, false, [&]() { cublas_Launcher(handle, MatA, MatB, MatC, r, h, k, batch_dim); });

    CHECK(cudaFree(MatA));
    CHECK(cudaFree(MatB));
    CHECK(cudaFree(MatC));
}

// ============================================================================
// MAIN
// ============================================================================
int main() {
    srand(42);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU attiva: " << prop.name << "\n";

    cublasHandle_t handle;
    cublasCreate(&handle);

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

    cublasDestroy(handle);
    return 0;
}