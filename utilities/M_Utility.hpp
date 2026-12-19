#pragma once

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

/* Function to check CUDA errors
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code: %d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}*/


// Function to measure time in seconds
double cpuSecond() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ((double)ts.tv_sec + (double)ts.tv_nsec * 1.e-9);
}

double correct_Time (double t0) {
    return (cpuSecond() - t0) * 1000.0;
}

//Check result
void checkResult(const float *hostRef, const float *gpuRef, const int size) {
    float epsilon = 1.0E-8;;
    bool match = true;
    for (int i = 0; i < size; i++) {
        if (std::fabs(hostRef[i] - gpuRef[i]) > epsilon) {
            match = false;
            printf("Arrays do not match!\n");
            printf("host %5.2f gpu %5.2f at current %d\n", hostRef[i], gpuRef[i], i);
            break;
        }
    }
    if (match) printf("Arrays match.\n\n");
}


