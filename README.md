# Project Structure

* **`matrix.h`** – Main header file containing data structure definitions (`Dense`, `COO`, `CSR`) and function signatures.
* **`mat_creator.hpp`** – Matrix generator (dense and controlled-sparsity matrices) in host memory.
* **`M_Utility.hpp`** – generic useful functions
* **`converter.cpp`** – Parser for `.mtx` files and conversion functions from dense format to `COO` and `CSR`.
* **`cpu_tester.cpp`** – Sequential CPU implementation used for result validation and speedup calculation.
* **`kernels.cu`** – Custom CUDA kernels 
* **`main.cu`** – Entry point and dispatcher: analyzes input matrices, selects the optimal computation strategy, and runs benchmarks.
* **`references.md`** – markdown files with links to website that helped me

# Build and Run 

First access to google colab via web or cli then:

```bash
!nvcc -O3 -arch=native main.cu kernels.cu mat_creator.cpp converter.cpp cpu_tester.cpp -lcublas -lcusparse -o cuAdaptGEMM
```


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

### M_Utility.hpp
1. Took existing timer and result check functions
2. Changed a little bit the result check function: std::abs should be better than abs for decimal number, added inline and const to prevent error when called by different classes.

### mat_creator.hpp
1. Wrote random generator with rand(), i've seen that is possible to use "uniform real distribution" to generate but it seemed useless to complicate the functions
2. Changed from cpp to hpp (more useful)
3. Corrected errors
4. RandomFloat() function should generate numbers from 0.0 to 1.0 , this is good because i can use it to calculate random probability to confront with the sparsity one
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