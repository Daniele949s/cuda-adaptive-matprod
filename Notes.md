## Hardware

Having google pro i have also google colab pro. So i can use an L4 or a A100 Gpu.
I'll both

# Todo

1. Implement dense kernel - parser - cpu_tester (for dense mtx) - header file - dense mtx generator
2. Extend kernel, generator and tester for dense x sparse 
3. Extend kernel and tester for sparse x sparse 
4. Create main
5. I've seen that my optimized functions, independently if they are AI optimized, are not optimal at all. Check existing open source libraries like OpenBLAS to upgrade mine.
5. Create report


# Progress

### Matrix.h
1. Took an existing implementation for starting point 
2. Modified it changing the 2D vector to 1D vector, apparently a 2D vector would cause errors because CUDA needs contiguous data.
To access a precise element in a matrix represented by a 1D vector i have to use the row * row_width + column formula to find it. So if i want (in a 4x4 matrix) the element(2,3) i have to find it using 2 * 4 + 3.
The index of the matrixes i'm using have to start ALWAYS from 0.
3. Rewrote methods
4. Optimized functions to try to have the fastes CPU calculus functions (to have a better comparison with the future gpu ones), used AI to help me doing this because to have better result i need to have the fastest cpu sequential calculus. Basically: by partitioning the matrices into fixed sub-blocks (32×32 or 64×64), data remains resident in the L1/L2 cache during computation. This reduces cache misses and improve spatial locality compared to the non-sub-blocks-dividing method. 

### Sparse_Matrix.h
1. Choose between using a open source library such as Eigen or generating a quick header for making things simple. Choose the generating option but maybe using Eigen would have been optimal
2. Generated a CPU multiplication 



### main.cu
1. first made the launcher of kernels, to pass a compile time tile size i can use <<>>
2. implemented calculation of grid and blocks dimension
3. implemented dispatcher (only work with matrix dimension rn), it selects the optimal CUDA kernel based on total workload size
* **Small matrices (`< 64³`):** Uses the **Naive** kernel to avoid overhead.
* **Medium matrices (`64³` to `256³`):** Uses **Shared Memory (`16×16` tiles)** to spawn more thread blocks and maximize GPU occupancy.
* **Large matrices (`≥ 256³`):** Uses **Shared Memory (`32×32` tiles)** to maximize data reuse and minimize global memory accesses.
4. implemented the function that executes tests and calculates time. Made the AI completely generate the code to do test for batch of matrix with CPU. Generally helped a lot with AI in this function to create better formatted otuput, calculate time ecc...
5. Implemented the main with matrices generation

### M_Utility.hpp
1. Took existing timer and result check functions
2. Changed a little bit the result check function: std::abs should be better than abs for decimal number, added inline and const to prevent error when called by different classes.

### mat_creator.hpp
nnz:non-zero-elements
- COO use lits of row, column, value across three arrays of length nnz. Simple but not optimal
- CSR compresses the row array into a row_ptr array of length (rows + 1) storing the starting index of each row in the col_idx and values arrays. More difficult but optimal

## kernel 
1. Adding almost everiwhere const and __restrict__ to make that access read_only cache
### naive dense kernel
1. Creating the first dense x dense multiplication, implementing it using an existing matrix sum implementation
2. Necessity to create another header 
3. Creating for every algorithm 2 separete kernel, one general (accept also 3D blocks and grids) and one 2D. The general should work for the 2D too but it would be slower to use the general one instead of one only for the 2D case. I have to create also a 3D case for calculus with matrix batch, being the scope of my project to do some sort of library i have to implement it too.
### shared memory dense kernel
1. Starting shared memory (dense x dense optimized version) kernel. Tooking an exsiting version from a website and upgrading it. "Same" concept as cpu optimized version
2. Decided to dinamically choose the tile_size , best choice is to use template
3. This things are, according to AI, the principal differences between my kernels and cuBLAS ones. I should improve my versione at least a little bit. This is what AI wrote:
"Key Optimizations to Approach cuBLAS Performance (Dense x Dense GEMM):
- 2D Register Tiling (Thread Coarsening): Compute an output sub-block (e.g., 4x4 or 8x8) per thread in registers to maximize arithmetic intensity and drastically cut Shared Memory reads. 
- Vectorized Memory Access (float4): Use 128-bit loads/stores to reduce instruction overhead and saturate Global Memory bandwidth. 
- Bank Conflict Avoidance: Apply Shared Memory padding (+1) or swizzling to prevent serialized warp accesses. 
- Double Buffering & Async Copy: Overlap Global Memory prefetching of the next tile with the computation of the current one to hide memory latency. 
- Warp-Level Tiling & Tensor Cores: Organize computation at the warp level and leverage hardware WMMA/MMA instructions (TF32/FP16) on modern architectures."
I will do nothing for now. Doing these things will probably require a much heavier AI usage and maybe it's out of scope.
## sparse x dense
1. Read a paper and some NVIDIA documentation: there are multiple possibilities of tiling (warp or thread) (as for every other tilling algorithm). For sparse x dense i found two algorithm: 
    Row-Splitting: Row split aims to assign each row to a different thread, warp, or CTA
    Merge-based: The essence of merge-based algorithms is to explicitly and evenly distribute the
                  nonzeroes across parallel processors (see the paper referenced for more details)
2. I'll try to implement both and make the dispatcher choose the best, because both are optimal in different occasion based on the division between nnz (non zero number) and the number of rows of the matrix (wich tells the average non zero number per row in the matrix).
3. I will not do a naive-slower version, the dense one will do good
4. I will do only the 2D version, apparently sparse algorithm's do not work properly with batches 

### Row-Splitting
1. I will use register tiling (because there is in the paper's algorithm). It stores data in thread-private registers. In the dense case i used shared memory tiling (that share data blocks across threads)
2. Mapped 1 warp to 1 row of matrix A, while each thread inside the warp handles a different column of B/C
3. threads load 32 non-zeros of the row and broadcast them directly through registers using __shfl_sync

**summary**: Row-Splitting divides the matrix into rows and stores the CSR coordinates in thread-private registers. It assigns 1 warp per row of A, and each thread inside the warp handles a different column of B and C. Finally, threads load the non-zeros from global memory into their private registers and broadcast them across the warp via registers (__shfl_sync).

### Merge-based
1. split the algorithm into two separate kernels (using a NZ_PER_BLOCK template parameter, similar to tile_size in the dense shared memory kernel). The paper suggests it to not re-do operations
2. First kernel does a binary search on row_ptr so every block gets assigned the exact same number of non-zeros NZ_PER_BLOCK and knows which row it starts from
3. Second kernel each warp processes its assigned chunk of non-zeros in groups of 32
4. Whenever the non-zero index crosses a row boundary row_ptr, the warp flushes the accumulated product into MatC. If the row is fully inside the block it does a direct write; if the row is split across two blocks it uses atomicAdd to avoid race conditions.

**summary**: The first kernel performs a binary search on row_ptr so that each chunk of the matrix is assigned the same number of non-zeros and knows which row it starts from. The second kernel makes each warp process its assigned chunk in groups of 32; when the non-zero index crosses a row boundary, the warp writes the product to MatC, handling race conditions (direct write vs. atomicAdd).
