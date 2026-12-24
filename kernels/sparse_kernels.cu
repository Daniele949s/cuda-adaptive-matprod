#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

//Row splitting
template <int TB>
__global__ void mul_SparseMatrix_RowSplitting_2D( const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values, const float* __restrict__ MatB,
    float* __restrict__ MatC, int r, int h, int k) {

    int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id   = thread_id >> 5;           // 1 warp = 1 riga di A
    int lane_id   = thread_id & 31;           // indice nel warp (0..31)
    int row       = warp_id;
    int col_B     = (blockIdx.y << 5) + lane_id;

    if (row >= r) return;

    int row_start = __ldg(&row_ptr[row]);
    int row_end   = __ldg(&row_ptr[row + 1]);

    float sum = 0.0f;
    bool valid_col = (col_B < k);

    float vals[TB];
    int   col_all[TB];
    float val_all[TB];

    int jj = row_start + lane_id;
    for (int jj_start = row_start; jj_start < row_end; jj_start += 32) {
        int   col = 0;
        float val = 0.0f;
        if (jj < row_end) {
            col = __ldg(&col_idx[jj]) * k;
            val = __ldg(&values[jj]);
        }
        jj += 32;

        for (int kk = 0; kk < 32; kk += TB) {
            #pragma unroll
            for (int ii = 0; ii < TB; ++ii) {
                col_all[ii] = __shfl_sync(0xffffffff, col, ii + kk);
                val_all[ii] = __shfl_sync(0xffffffff, val, ii + kk);
                vals[ii] = valid_col ? val_all[ii] * __ldg(&MatB[col_all[ii] + col_B]) : 0.0f;
            }
            #pragma unroll
            for (int ii = 0; ii < TB; ++ii) {
                sum += vals[ii];
            }
        }
    }

    if (valid_col) {
        MatC[row * k + col_B] = sum;
    }
}

//Merge based

// Fase 1: Ricerca binaria su row_ptr per assegnare NZ_PER_BLOCK non-zeri a ogni blocco
template <int NZ_PER_BLOCK>
__global__ void spmm_MergePartition(
    const int* __restrict__ row_ptr,
    int* __restrict__ tile_start_row,
    int r, int nnz, int num_tiles)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid > num_tiles) return;

    int target_nz = tid * NZ_PER_BLOCK;
    if (target_nz > nnz) target_nz = nnz;

    // Upper bound - 1 su row_ptr[0..r]
    int lo = 0, hi = r;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (row_ptr[mid] <= target_nz) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    tile_start_row[tid] = lo;
}

// Fase 2: Calcolo bilanciato (1 warp per blocco = NZ_PER_BLOCK non-zeri x 32 colonne di B)
template <int NZ_PER_BLOCK>
__global__ void spmm_MergeCompute_2D(
    const int* __restrict__ row_ptr,
    const int* __restrict__ col_idx,
    const float* __restrict__ values,
    const int* __restrict__ tile_start_row,
    const float* __restrict__ MatB,
    float* __restrict__ MatC,
    int r, int k, int nnz)
{
    int tile_id = blockIdx.x;
    int lane_id = threadIdx.x;                  // 0..31
    int col_B   = (blockIdx.y << 5) + lane_id;  // colonna di B/C
    bool valid_col = (col_B < k);

    int nz_begin = tile_id * NZ_PER_BLOCK;
    int nz_end   = nz_begin + NZ_PER_BLOCK;
    if (nz_end > nnz) nz_end = nnz;
    if (nz_begin >= nz_end) return;

    int curr_row = tile_start_row[tile_id];
    while (curr_row < r && __ldg(&row_ptr[curr_row + 1]) <= nz_begin) {
        curr_row++;
    }
    int curr_row_start = __ldg(&row_ptr[curr_row]);
    int curr_row_end   = __ldg(&row_ptr[curr_row + 1]);

    float sum = 0.0f;

    // Elabora i non-zeri del blocco a chunk di 32 per broadcast coalescente
    for (int chunk = nz_begin; chunk < nz_end; chunk += 32) {
        int nz_idx = chunk + lane_id;
        int   my_col = 0;
        float my_val = 0.0f;
        if (nz_idx < nz_end) {
            my_col = __ldg(&col_idx[nz_idx]) * k;
            my_val = __ldg(&values[nz_idx]);
        }

        int chunk_len = nz_end - chunk;
        if (chunk_len > 32) chunk_len = 32;

        for (int j = 0; j < chunk_len; ++j) {
            int nz = chunk + j;

            // Se siamo passati alla riga successiva, scarica l'accumulatore
            while (nz >= curr_row_end) {
                if (valid_col) {
                    if (curr_row_start < nz_begin) {
                        // Riga spezzata col blocco precedente -> somma atomica
                        atomicAdd(&MatC[curr_row * k + col_B], sum);
                    } else {
                        // Riga interamente contenuta nel blocco -> scrittura diretta
                        MatC[curr_row * k + col_B] = sum;
                    }
                }
                sum = 0.0f;
                curr_row++;
                curr_row_start = curr_row_end;
                curr_row_end   = __ldg(&row_ptr[curr_row + 1]);
            }

            int   b_row_offset = __shfl_sync(0xffffffff, my_col, j);
            float a_val        = __shfl_sync(0xffffffff, my_val, j);
            if (valid_col) {
                sum += a_val * __ldg(&MatB[b_row_offset + col_B]);
            }
        }
    }

    // Scarica l'ultima riga attiva del blocco
    if (valid_col && curr_row < r) {
        if (curr_row_start < nz_begin || curr_row_end > nz_end) {
            atomicAdd(&MatC[curr_row * k + col_B], sum);
        } else {
            MatC[curr_row * k + col_B] = sum;
        }
    }
}