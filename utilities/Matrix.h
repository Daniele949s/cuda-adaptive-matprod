#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef MATRIX_H 
#define MATRIX_H  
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

  // Print Matrix 
  void print() const {
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < cols; ++j)
        std::cout << std::fixed << std::setprecision(4) << std::setw(10)
                  << data[i * cols + j] << " ";
      std::cout << std::endl;
    }
  }

  void print(const std::string &text) const {
    std::cout << text << std::endl;
    print();
    std::cout << std::endl;
  }

  // Matrix Addition
  Matrix operator+(const Matrix &other) const {
    if (rows != other.rows || cols != other.cols)
      throw std::invalid_argument("Matrix dimensions must match for addition.");

    Matrix result(rows, cols);
    for (size_t i = 0; i < rows * cols; ++i)
      result.data[i] = data[i] + other.data[i];

    return result;
  }

  // Matrix multiplication
  Matrix operator*(const Matrix &other) const {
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

  //transpose
  Matrix transpose() const {
      Matrix result(cols, rows);
      constexpr size_t BLOCK_SIZE = 32; //constexpr makes that the compiler know the number before execution

      for (size_t i = 0; i < rows; i += BLOCK_SIZE) {
          for (size_t j = 0; j < cols; j += BLOCK_SIZE) {
              size_t max_i = std::min(i + BLOCK_SIZE, rows);
              size_t max_j = std::min(j + BLOCK_SIZE, cols);

              for (size_t bi = i; bi < max_i; ++bi) {
                  for (size_t bj = j; bj < max_j; ++bj) {
                      result.data[bj * rows + bi] = data[bi * cols + bj];
                  }
              }
          }
      }
      return result;
  }
};
#endif