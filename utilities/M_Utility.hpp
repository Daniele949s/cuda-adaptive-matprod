#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

// Function to check CUDA errors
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

#define CHECK_CUBLAS(call) \
{ \
    const cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) \
    { \
        printf("cuBLAS Error: %s:%d, code: %d\n", __FILE__, __LINE__, static_cast<int>(status)); \
        exit(1); \
    } \
}

#define CHECK_CUSPARSE(call) \
{ \
    const cusparseStatus_t status = call; \
    if (status != CUSPARSE_STATUS_SUCCESS) \
    { \
        printf("cuSPARSE Error: %s:%d, code: %d, reason: %s\n", \
               __FILE__, __LINE__, static_cast<int>(status), cusparseGetErrorString(status)); \
        exit(1); \
    } \
}


// Function to measure time in seconds
inline double cpuSecond() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}

inline double correct_Time (double t0) {
    return (cpuSecond() - t0) * 1000.0;
}

//Check result
inline void checkResult(const float *hostRef, const float *gpuRef, const int size) {
    float epsilon = 1.0E-4f;
    bool match = true;
    for (int i = 0; i < size; i++) {
        float diff = std::fabs(hostRef[i] - gpuRef[i]);
        float scale = std::max(1.0f, std::max(std::fabs(hostRef[i]), std::fabs(gpuRef[i])));
        if (diff > epsilon * scale) {
            match = false;
            printf("Arrays do not match!\n");
            printf("host %.6f gpu %.6f at current %d\n", hostRef[i], gpuRef[i], i);
            break;
        }
    }
    if (match) printf("Arrays match.\n\n");
}
