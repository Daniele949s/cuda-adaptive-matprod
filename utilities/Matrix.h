#pragma once

#include <algorithm>
#include <stdexcept>
#include <vector>

template <typename T>
struct Matrix {
  std::vector<T> data;
  size_t rows, cols;

  //Constructor 1 (default matrix)
  Matrix(size_t r, size_t c, T initVal = 0) : data(r * c, initVal), rows(r), cols(c) {}

  //Constructor 2 (matrix from existing vector)
  Matrix(size_t r, size_t c, const std::vector<T> &values) : data(values), rows(r), cols(c) {
    if (values.size() != r * c)
      throw std::invalid_argument("Vector size does not match matrix dimensions.");
  }

  // Matrix multiplication
  Matrix operator*(const  Matrix &other)  const {
      if (cols != other.rows)
          throw std::invalid_argument("Invalid dimensions for matrix multiplication.");

      Matrix result(rows, other.cols, 0);
      constexpr size_t BLOCK_SIZE = 64; //constexpr makes that the compiler know the number before execution
      for (size_t i = 0; i < rows; i += BLOCK_SIZE) {
          for (size_t k = 0; k < cols; k += BLOCK_SIZE) {
              for (size_t j = 0; j < other.cols; j += BLOCK_SIZE) {   
                  //calculating min size between index of position (row or column) + max block size and number of row or column            
                  size_t max_i = std::min(i + BLOCK_SIZE, rows);
                  size_t max_k = std::min(k + BLOCK_SIZE, cols);
                  size_t max_j = std::min(j + BLOCK_SIZE, other.cols);
                  for (size_t bi = i; bi < max_i; ++bi) {
                      for (size_t bk = k; bk < max_k; ++bk) {
                          T a_val = data[bi * cols + bk]; 
                          for (size_t bj = j; bj < max_j; ++bj) {
                              result.data[bi * other.cols + bj] += a_val * other.data[bk * other.cols + bj];
                          }
                      }
                  }
              }
          }
      }
      return result;
  }
};
