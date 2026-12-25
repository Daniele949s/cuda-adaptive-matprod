#pragma once

#include <vector>
#include <stdexcept>
#include "Matrix.h"

template <typename T>
struct SparseMatrixCSR {
    size_t rows, cols, nnz;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<T>   values;

    //conversion to csr
    SparseMatrixCSR(const Matrix<T>& dense) : rows(dense.rows), cols(dense.cols), nnz(0), row_ptr(dense.rows + 1, 0) {
        for (size_t i = 0; i < rows; ++i) {
            for (size_t j = 0; j < cols; ++j) {
                T val = dense.data[i * cols + j];
                //Cast is needed because data type isn't known
                if (val != static_cast<T>(0)) {
                    //Put value in the end of the vector
                    col_idx.push_back(static_cast<int>(j));
                    values.push_back(val);
                }
            }
            row_ptr[i + 1] = static_cast<int>(values.size());
        }
        nnz = values.size();
    }

    //cpu sparse x dense
    Matrix<T> multiply_Dense(const Matrix<T>& B) const {
        if (cols != B.rows) {
            throw std::invalid_argument("Invalid dimensions for SpMM.");
        }
        Matrix<T> C(rows, B.cols, static_cast<T>(0));
        for (size_t i = 0; i < rows; ++i) {
            for (int idx = row_ptr[i]; idx < row_ptr[i + 1]; ++idx) {
                int col = col_idx[idx];
                T a_val = values[idx];
                for (size_t j = 0; j < B.cols; ++j) {
                    C.data[i * B.cols + j] += a_val * B.data[col * B.cols + j];
                }
            }
        }
        return C;
    }

    static float getSparsity(const Matrix<T>& dense) {
        size_t zeros = 0;
        for (const T& val : dense.data) {
            if (val == static_cast<T>(0)) zeros++;
        }
        return static_cast<float>(zeros) / static_cast<float>(dense.data.size());
    }

    float getSkewRatio() const {
        if (nnz == 0 || rows == 0) return 0.0f;
        int max_row_nnz = 0;
        for (size_t i = 0; i < rows; ++i) {
            int row_nnz = row_ptr[i + 1] - row_ptr[i];
            if (row_nnz > max_row_nnz) max_row_nnz = row_nnz;
        }
        float avg_row_nnz = static_cast<float>(nnz) / static_cast<float>(rows);
        return static_cast<float>(max_row_nnz) / avg_row_nnz;
    }
};
