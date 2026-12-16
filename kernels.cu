#include "Matrix.hpp"
#include "M_Utility.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>


// CUDA kernel for matrix multiplication (2D grid and 2D block)
// This is the generic kernel that can be used for all configurations
// by adjusting the launch parameters in the main function
__global__ void mul_MatrixNaive_3D(float *MatA, float *MatB, float *MatC, int r, int h, int k, int batch_dim) {

    //Matrix A has r rows and h column
    //Matrix B has h rows and k column 
    //Matrix C has r rows and k column

    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int iz = blockIdx.z * blockDim.z + threadIdx.z;

   if (ix < k && iy < r && z < batch_dim){
        float sum = 0.0f;
        for (int bh = 0; bh < h; bh++){
            sum += MatA[iy * h + bh + (iz*r*h)] * MatB[bh * k + ix + (iz*h*k)];
        }
        MatC[iy * k + ix + (iz*r*k)] = sum;
    }    
}

__global__ void mul_MatrixNaive_2D(float *MatA, float *MatB, float *MatC, int r, int h, int k) {

    //Matrix A has r rows and h column
    //Matrix B has h rows and k column 
    //Matrix C has r rows and k column

    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;

    if (ix < k && iy < r){
        float sum = 0.0f;
        for (int bh = 0; bh < h; bh++){
            sum += MatA[iy * h + bh] * MatB[bh * k + ix];
        }
        MatC[iy * k + ix] = sum;
    }    
}






