## Project Structure

* **`matrix.h`** – Main header file containing data structure definitions (`Dense`, `COO`, `CSR`) and function signatures.
* **`mat_creator.cpp`** – Matrix generator (dense and controlled-sparsity matrices) in host memory.
* **`converter.cpp`** – Parser for `.mtx` files and conversion functions from dense format to `COO` and `CSR`.
* **`cpu_tester.cpp`** – Sequential CPU implementation used for result validation and speedup calculation.
* **`kernels.cu`** – Custom CUDA kernels 
* **`main.cu`** – Entry point and dispatcher: analyzes input matrices, selects the optimal computation strategy, and runs benchmarks.

## Build and Run 

First access to google colab via web or cli then:

```bash
!nvcc -O3 -arch=native main.cu kernels.cu mat_creator.cpp converter.cpp cpu_tester.cpp -lcublas -lcusparse -o cuAdaptGEMM
```


## Todo

1. Implement dense kernel - parser - cpu_tester (for dense mtx) - header file - dense mtx generator
2. Extend kernel, generator and tester for dense x sparse 
3. Extend kernel and tester for sparse x sparse 
4. Create main
5. Create report


## Progress

# Matrix.h
1. Took an existing file for starting point 
2. Modified it changing the 2D vector to 1D vector, apparently a 2D vector would cause errors because CUDA needs contiguous data.
To access a precise element in a matrix represented by a 1D vector i have to use the row * row_width + column formula to find it. So if i want (in a 4x4 matrix) the element(2,3) i have to find it using 2 * 4 + 3.
The index of the matrixes i'm using have to start ALWAYS from 0.
3. Rewrote methods
4. Optimized functions to try to have the fastes CPU calculus functions (to have a better comparison with the future gpu ones), used AI to help me doing this because to have better result i need to have the fastest cpu sequential calculus. Basically: by partitioning the matrices into fixed sub-blocks (e.g., 32×32 or 64×64), data remains resident in the L1/L2 cache during computation, significantly reducing cache misses and improving spatial locality compared to naive row/column traversals.
# mat_creator.cpp
1. Wrote random generator with rand(), i've seen that is possible to use "uniform real distribution" to generate but it seemed useless to complicate the functions