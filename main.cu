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
            mul_MatrixNaive_3D<<<grid, block>>>(MatA, MatB, Matc, r, h, k, batch_dim);
        } else if (type == kernel_Type::SHARED){
            if (tile_size == 16) {
                mul_MatrixShared_3D<16><<<grid, block>>>(MatA, MatB, Matc, r, h, k, batch_dim);
            } else if (tile_size == 32) {
                mul_MatrixShared_3D<32><<<grid, block>>>(MatA, MatB, Matc, r, h, k, batch_dim);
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




// Helper per misurare il tempo di esecuzione (in ms) di un lancio GPU
template <typename LaunchFunc>
double measureGpuMs(LaunchFunc launch) {
    // Warm-up per evitare il costo di prima inizializzazione
    launch();
    CHECK(cudaDeviceSynchronize());

    double t_start = cpuSecond();
    launch();
    CHECK(cudaDeviceSynchronize());
    double t_end = cpuSecond();

    return (t_end - t_start) * 1000.0;
}


/Test
void run_Test(cublasHandle_t handle, int r, int h, int k, int batch_dim, bool run_cpu = true) {
    std::cout << "\n====================================================================\n";
    std::cout << "BENCHMARK: A(" << r << "x" << h << ") * B(" << h << "x" << k << ")"
              << " | Batch = " << batch_dim << "\n";
    std::cout << "====================================================================\n";

    // 1. Generazione matrici con il tuo matrix_Gen_Float
    Matrix<float> A = matrix_Gen_Float(static_cast<size_t>(batch_dim) * r, h);
    Matrix<float> B = matrix_Gen_Float(static_cast<size_t>(batch_dim) * h, k);

    Matrix<float> C_naive(static_cast<size_t>(batch_dim) * r, k);
    Matrix<float> C_shared16(static_cast<size_t>(batch_dim) * r, k);
    Matrix<float> C_shared32(static_cast<size_t>(batch_dim) * r, k);
    Matrix<float> C_disp(static_cast<size_t>(batch_dim) * r, k);
    Matrix<float> C_cublas(static_cast<size_t>(batch_dim) * r, k);

    // 2. Allocazione memoria GPU e copia Host -> Device
    size_t bytesA = A.data.size() * sizeof(float);
    size_t bytesB = B.data.size() * sizeof(float);
    size_t bytesC = C_naive.data.size() * sizeof(float);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CHECK(cudaMalloc(&d_A, bytesA));
    CHECK(cudaMalloc(&d_B, bytesB));
    CHECK(cudaMalloc(&d_C, bytesC));

    CHECK(cudaMemcpy(d_A, A.data.data(), bytesA, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_B, B.data.data(), bytesB, cudaMemcpyHostToDevice));

    // 3. Test CPU (usando operator* di Matrix.h e cpuSecond di M_Utility.hpp)
    double cpu_ms = 0.0;
    Matrix<float> C_cpu(1, 1);
    if (run_cpu && batch_dim == 1) {
        double t_start = cpuSecond();
        C_cpu = A * B;
        cpu_ms = (cpuSecond() - t_start) * 1000.0;
    }

    // 4. Test GPU SENZA dispatcher (lanci espliciti)
    double naive_ms = measureGpuMs([&]() {
        kernel_Launcher(kernel_Type::NAIVE, 16, d_A, d_B, d_C, r, h, k, batch_dim);
    });
    CHECK(cudaMemcpy(C_naive.data.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    double shared16_ms = measureGpuMs([&]() {
        kernel_Launcher(kernel_Type::SHARED, 16, d_A, d_B, d_C, r, h, k, batch_dim);
    });
    CHECK(cudaMemcpy(C_shared16.data.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    double shared32_ms = measureGpuMs([&]() {
        kernel_Launcher(kernel_Type::SHARED, 32, d_A, d_B, d_C, r, h, k, batch_dim);
    });
    CHECK(cudaMemcpy(C_shared32.data.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    // 5. Test GPU CON dispatcher
    double disp_ms = measureGpuMs([&]() {
        dispatcher(d_A, d_B, d_C, r, h, k, batch_dim);
    });
    CHECK(cudaMemcpy(C_disp.data.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    // 6. Test cuBLAS
    double cublas_ms = measureGpuMs([&]() {
        cublas_Launcher(handle, d_A, d_B, d_C, r, h, k, batch_dim);
    });
    CHECK(cudaMemcpy(C_cublas.data.data(), d_C, bytesC, cudaMemcpyDeviceToHost));

    // 7. Verifica correttezza con checkResult
    const float* ref = (run_cpu && batch_dim == 1) ? C_cpu.data.data() : C_naive.data.data();
    const int total_elems = static_cast<int>(C_naive.data.size());

    std::cout << "[Check Naive]      "; checkResult(ref, C_naive.data.data(), total_elems);
    std::cout << "[Check Shared 16]  "; checkResult(ref, C_shared16.data.data(), total_elems);
    std::cout << "[Check Shared 32]  "; checkResult(ref, C_shared32.data.data(), total_elems);
    std::cout << "[Check Dispatcher] "; checkResult(ref, C_disp.data.data(), total_elems);

    // 8. Stampa riepilogo tempi e GFLOP/s
    double total_flops = 2.0 * static_cast<double>(batch_dim) * r * h * k;
    auto toGflops = [&](double ms) { return (ms > 0.0) ? (total_flops / (ms * 1e6)) : 0.0; };

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Metodo                  | Tempo (ms) | GFLOP/s\n";
    std::cout << "------------------------|------------|----------\n";
    if (run_cpu && batch_dim == 1) {
        std::cout << "CPU Blocked (64x64)     | " << std::setw(10) << cpu_ms      << " | " << std::setw(8) << toGflops(cpu_ms)      << "\n";
    }
    std::cout << "GPU Naive (no disp)     | " << std::setw(10) << naive_ms    << " | " << std::setw(8) << toGflops(naive_ms)    << "\n";
    std::cout << "GPU Shared 16 (no disp) | " << std::setw(10) << shared16_ms << " | " << std::setw(8) << toGflops(shared16_ms) << "\n";
    std::cout << "GPU Shared 32 (no disp) | " << std::setw(10) << shared32_ms << " | " << std::setw(8) << toGflops(shared32_ms) << "\n";
    std::cout << "GPU Dispatcher          | " << std::setw(10) << disp_ms     << " | " << std::setw(8) << toGflops(disp_ms)     << "\n";
    std::cout << "cuBLAS                  | " << std::setw(10) << cublas_ms   << " | " << std::setw(8) << toGflops(cublas_ms)   << "\n";

    // 9. Pulizia memoria GPU
    CHECK(cudaFree(d_A));
    CHECK(cudaFree(d_B));
    CHECK(cudaFree(d_C));
}

// ============================================================================
// MAIN
// ============================================================================
int main() {
    srand(42);

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU attiva: " << prop.name << "\n";

    // Test 2D quadrati (confronto TILE_SIZE 16 vs 32)
    runBenchmarkCase(512,  512,  512,  1, 32, true);
    runBenchmarkCase(1024, 1024, 1024, 1, 16, true);
    runBenchmarkCase(1024, 1024, 1024, 1, 32, false);
    runBenchmarkCase(2048, 2048, 2048, 1, 32, false);
    runBenchmarkCase(4096, 4096, 4096, 1, 32, false);

    // Test 2D rettangolari non multipli di 32 (verifica boundary check)
    runBenchmarkCase(1000, 1500, 800,  1, 32, false);

    // Test 3D batched
    runBenchmarkCase(256,  256,  256, 32, 32, false);

    return 0;
}