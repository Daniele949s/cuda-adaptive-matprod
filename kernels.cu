#include "Matrix.hpp"
#include "M_Utility.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>



// CUDA kernels for matrix multiplication 

//Naive 3D case (useful for batches of matrix)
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

//Naive 2D case  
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


//Shared memory 3D case 
template <int TILE_SIZE> //dynamic choice of the tile size
__global__ void mul_MatrixShared_3D(const float* __restrict__ MatA, const float* __restrict__ MatB, float* __restrict__ MatC, int r, int h, int k, int batch_dim)
{
    //Shared memory for tiles of A and B
    __shared__ float shared_A[TILE_SIZE][TILE_SIZE];
    __shared__ float shared_B[TILE_SIZE][TILE_SIZE];

    //Thread row and column 
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int iz = blockIdx.z * blockDim.z + threadIdx.z;

    float sum = 0.0f;

    // Loop over the tiles of the input matrices
    for (int bh = 0; bh < (h + TILE_SIZE - 1) / TILE_SIZE; ++bh)
    {
        // Load elements of A into shared memory
        if (iy < r && (bh * TILE_SIZE + tx) < h && iz < batch_dim) 
        {
            shared_A[ty][tx] = MatA[iy * h + bh * TILE_SIZE + tx + (iz * r * h)];
        } else 
        {
            //setting out-of-bounds elements to zero to ensure that out-of-bound threads do not contribute invalid values to final result
            shared_A[ty][tx] = 0.0f;
        }
        // Load elements of B into shared memory
        if (ix < k && (bh * TILE_SIZE + ty) < h && iz < batch_dim) 
        {
            shared_B[ty][tx] = MatB[(bh * TILE_SIZE + ty) * k + ix + (iz * h * k)];
        } else 
        {
            shared_B[ty][tx] = 0.0f;
        }
        // Synchronize to ensure all threads have loaded their elements
        __syncthreads();

        // Compute the partial result
        #pragma unroll
        for (int t = 0; t < TILE_SIZE; ++t) {
            sum += shared_A[ty][t] * shared_B[t][tx];
        }

        // Synchronize to ensure all threads have completed the computation
        __syncthreads();
    }

    // Write the result to global memory
    if (ix < k && iy < r && iz < batch_dim) {
        MatC[iy * k + ix + (iz * r * k)] = sum;
    }
}


//Shared memory 2D case 
template <int TILE_SIZE> //dynamic choice of the tile size
__global__ void mul_MatrixShared_2D(const float* __restrict__ MatA, const float* __restrict__ MatB, float* __restrict__ MatC, int r, int h, int k)
{
    //Shared memory for tiles of A and B
    __shared__ float shared_A[TILE_SIZE][TILE_SIZE];
    __shared__ float shared_B[TILE_SIZE][TILE_SIZE];

    //Thread row and column 
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int iy = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;

    // Loop over the tiles of the input matrices
    for (int bh = 0; bh < (h + TILE_SIZE - 1) / TILE_SIZE; ++bh)
    {
        // Load elements of A into shared memory
        if (iy < r && (bh * TILE_SIZE + tx) < h) 
        {
            shared_A[ty][tx] = MatA[iy * h + bh * TILE_SIZE + tx];
        } else 
        {
            //setting out-of-bounds elements to zero to ensure that out-of-bound threads do not contribute invalid values to final result
            shared_A[ty][tx] = 0.0f;
        }
        // Load elements of B into shared memory
        if (ix < k && (bh * TILE_SIZE + ty) < h) 
        {
            shared_B[ty][tx] = MatB[(bh * TILE_SIZE + ty) * k + ix];
        } else 
        {
            shared_B[ty][tx] = 0.0f;
        }
        // Synchronize to ensure all threads have loaded their elements
        __syncthreads();

        // Compute the partial result
        #pragma unroll
        for (int t = 0; t < TILE_SIZE; ++t) {
            sum += shared_A[ty][t] * shared_B[t][tx];
        }

        // Synchronize to ensure all threads have completed the computation
        __syncthreads();
    }

    // Write the result to global memory
    if (iy < r && ix < k) {
        MatC[iy * k + ix] = sum;
    }
}






