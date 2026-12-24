#pragma once
#include <cuda_runtime.h>

//Row splitting
__global__ void mul_SparseMatrix_RowSplitting_2D( const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values, const float* __restrict__ MatB,
    float* __restrict__ MatC, int r, int k) {


    //Matrix A has r rows and h column
    //Matrix B has h rows and k column 
    //Matrix C has r rows and k column

    int thread_id   = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id     = thread_id >> 5;           //identical but faster at thread_id / 32. shift right 
    int lane_id     = thread_id & 31;           //identical but fatser at thread_id % 32. 5 less significative bit
    unsigned int iy = warp_id;
    unsigned int ix = (blockIdx.y << 5) + lane_id;

    if (iy >= r) return;

    //fetch start and end offsets for row iy
    int row_start = row_ptr[iy];
    int row_end   = row_ptr[iy + 1];

    float sum = 0.0f;
    bool valid_col = (ix < k);

    //read 32 consecutive non-zeros of row iy per iteration
    for (int jj_start = row_start; jj_start < row_end; jj_start += 32) {
        int   jj  = jj_start + lane_id;
        int   col = 0;
        float val = 0.0f;
        if (jj < row_end) {
            col = col_idx[jj] * k;
            val = values[jj];
        }

        //share each non-zero across all 32 columns of B
        int chunk_len = row_end - jj_start;
        if (chunk_len > 32) chunk_len = 32;
        for (int ii = 0; ii < chunk_len; ++ii) {
            // Every thread in the warp (activated by 0xffffffff) reads directly from lane ii
            // via register-to-register shuffle, bypassing global and shared memory
            int   c = __shfl_sync(0xffffffff, col, ii);
            float v = __shfl_sync(0xffffffff, val, ii);
            if (valid_col) {
                sum += v * MatB[c + ix];
            }
        }
    }

    //store into MatC(iy, ix)
    if (valid_col) {
        MatC[iy * k + ix] = sum;
    }
}

//Merge based
//assign NZ_PER_BLOCK non-zeros to each tile and find its starting row
template <int NZ_PER_BLOCK>
__global__ void mul_SparseMatrix_MergePartition_2D (const int* __restrict__ row_ptr, int* __restrict__ tile_start_row,
    int r, int nnz, int num_tiles) {
        
    unsigned int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix > num_tiles) return;

    int target_nz = ix * NZ_PER_BLOCK;
    if (target_nz > nnz) target_nz = nnz;

    // Upper bound - 1 search on row_ptr[0..r]
    int lo = 0, hi = r;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (row_ptr[mid] <= target_nz) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    tile_start_row[ix] = lo;
}

//warp processes NZ_PER_BLOCK non-zeros across 32 columns of B
template <int NZ_PER_BLOCK>
__global__ void mul_SparseMatrix_MergeCompute_2D( const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
    const int* __restrict__ tile_start_row, const float* __restrict__ MatB, float* __restrict__ MatC, int r, int k, int nnz) {
    
    //Matrix A has r rows and h column
    //Matrix B has h rows and k column 
    //Matrix C has r rows and k column

    unsigned int iy = blockIdx.x;
    int lane_id     = threadIdx.x;                  // 0..31
    unsigned int ix = (blockIdx.y << 5) + lane_id;  // column index of B/C
    bool valid_col  = (ix < k);

    //compute start and end non-zero indices for block iy
    int nz_begin = iy * NZ_PER_BLOCK;
    int nz_end   = nz_begin + NZ_PER_BLOCK;
    if (nz_end > nnz) nz_end = nnz;
    if (nz_begin >= nz_end) return;

    //retrieve starting row from partition array
    int curr_row       = tile_start_row[iy];
    int curr_row_start = row_ptr[curr_row];
    int curr_row_end   = row_ptr[curr_row + 1];

    float sum = 0.0f;

    //load non-zeros in groups of 32 for coalesced memory access
    for (int chunk = nz_begin; chunk < nz_end; chunk += 32) {
        int nz_idx = chunk + lane_id;
        int   my_col = 0;
        float my_val = 0.0f;
        if (nz_idx < nz_end) {
            my_col = col_idx[nz_idx] * k;
            my_val = values[nz_idx];
        }

        int chunk_len = nz_end - chunk;
        if (chunk_len > 32) chunk_len = 32;

        for (int j = 0; j < chunk_len; ++j) {
            int nz = chunk + j;

            //flush partial sum when crossing row_ptr boundaries
            while (nz >= curr_row_end) {
                if (valid_col) {
                    if (curr_row_start < nz_begin) {
                        //Row split across tiles -> atomic accumulation required
                        atomicAdd(&MatC[curr_row * k + ix], sum);
                    } else {
                        //Row fully contained in this tile -> direct write
                        MatC[curr_row * k + ix] = sum;
                    }
                }
                sum = 0.0f;
                curr_row++;
                curr_row_start = curr_row_end;
                curr_row_end   = row_ptr[curr_row + 1];
            }

            //broadcast element j to all 32 lanes and accumulate
            int   b_row_offset = __shfl_sync(0xffffffff, my_col, j);
            float a_val        = __shfl_sync(0xffffffff, my_val, j);
            if (valid_col) {
                sum += a_val * MatB[b_row_offset + ix];
            }
        }
    }

    //write out the last active row of the tile
    if (valid_col && curr_row < r) {
        if (curr_row_start < nz_begin || curr_row_end > nz_end) {
            atomicAdd(&MatC[curr_row * k + ix], sum);
        } else {
            MatC[curr_row * k + ix] = sum;
        }
    }
}