# Project Structure

* **`Matrix.h`** – Main header file
* **`Sparse_Matrix.h`** – Header for sparse matrices
* **`mat_creator.hpp`** – Matrix generator (dense and controlled-sparsity matrices) in host memory.
* **`M_Utility.hpp`** – generic useful functions
* **`converter.hpp`** – Parser for `.mtx` files and conversion functions from dense format to `COO` and `CSR`. **"eliminated"**
* **`kernels.cu`** – Custom CUDA kernels 
* **`main.cu`** – Entry point and dispatcher: analyzes input matrices, selects the optimal computation strategy, and runs benchmarks.
* **`references.md`** – markdown files with links to website that helped me
* **`notes.md`** – notes taking during the development

## Build and Run 

First access to google colab via web or cli then:

```bash
nvcc -O3 -arch=native main.cu -lcublas -lcusparse -o cuAdaptGEMM
```
