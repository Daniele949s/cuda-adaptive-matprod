# Project Structure

* **`matrix.h`** – Main header file containing data structure definitions (`Dense`, `COO`, `CSR`) and function signatures.
* **`mat_creator.hpp`** – Matrix generator (dense and controlled-sparsity matrices) in host memory.
* **`M_Utility.hpp`** – generic useful functions
* **`converter.hpp`** – Parser for `.mtx` files and conversion functions from dense format to `COO` and `CSR`. **"eliminated"**
* **`kernels.cu`** – Custom CUDA kernels 
* **`main.cu`** – Entry point and dispatcher: analyzes input matrices, selects the optimal computation strategy, and runs benchmarks.
* **`references.md`** – markdown files with links to website that helped me

#Tests

## Build and Run 

First access to google colab via web or cli then:

```bash
nvcc -O3 -arch=native main.cu -lcublas -o cuAdaptGEMM
```
## Hardware

Having google pro i have also google colab pro. So i can use an L4 or a A100 Gpu.
I'll use mainly the L4, using the A100 maybe for final tests (just to see)

# Todo

1. Implement dense kernel - parser - cpu_tester (for dense mtx) - header file - dense mtx generator
2. Extend kernel, generator and tester for dense x sparse 
3. Extend kernel and tester for sparse x sparse 
4. Create main
5. I've seen that my optimized functions, independently if they are AI optimized, are not optimal at all. Check existing open source libraries like OpenBLAS to upgrade mine.
5. Create report


# Progress

### Matrix.h
1. Took an existing file for starting point 
2. Modified it changing the 2D vector to 1D vector, apparently a 2D vector would cause errors because CUDA needs contiguous data.
To access a precise element in a matrix represented by a 1D vector i have to use the row * row_width + column formula to find it. So if i want (in a 4x4 matrix) the element(2,3) i have to find it using 2 * 4 + 3.
The index of the matrixes i'm using have to start ALWAYS from 0.
3. Rewrote methods
4. Optimized functions to try to have the fastes CPU calculus functions (to have a better comparison with the future gpu ones), used AI to help me doing this because to have better result i need to have the fastest cpu sequential calculus. Basically: by partitioning the matrices into fixed sub-blocks (32×32 or 64×64), data remains resident in the L1/L2 cache during computation. This reduces cache misses and improve spatial locality compared to the non-sub-blocks-dividing method. 
### Sparse_Matrix.h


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