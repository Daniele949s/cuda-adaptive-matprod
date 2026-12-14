#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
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

  // Matrix Multiplication
  Matrix operator*(const Matrix &other) const {
    if (cols != other.rows)
      throw std::invalid_argument("Invalid dimensions for matrix multiplication.");

    Matrix result(rows, other.cols, 0);
    for (size_t i = 0; i < rows; ++i)
      for (size_t k = 0; k < cols; ++k)
        for (size_t j = 0; j < other.cols; ++j)
          result.data[i * other.cols + j] += data[i * cols + k] * other.data[k * other.cols + j];

    return result;
  }

  // Transpose
  Matrix transpose() const {
    Matrix result(cols, rows);
    for (size_t i = 0; i < rows; ++i)
      for (size_t j = 0; j < cols; ++j)
        result.data[j * rows + i] = data[i * cols + j];

    return result;
  }
};