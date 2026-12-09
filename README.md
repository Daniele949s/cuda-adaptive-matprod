## Project Structure

* **`matrix.h`** – Main header file containing data structure definitions (`Dense`, `COO`, `CSR`) and function signatures.
* **`mat_creator.cpp`** – Matrix generator (dense and controlled-sparsity matrices) in host memory.
* **`converter.cpp`** – Parser for `.mtx` files and conversion functions from dense format to `COO` and `CSR`.
* **`cpu_tester.cpp`** – Sequential CPU implementation used for result validation and speedup calculation.
* **`kernels.cu`** – Custom CUDA kernels (Naive, Shared Memory Tiled, Sparse COO/CSR) and benchmark wrappers for `cuBLAS` and `cuSPARSE`.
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