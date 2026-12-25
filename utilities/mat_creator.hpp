#pragma once

#include "Matrix.h"
#include <cstdlib>
#include <vector>
#include <stdexcept>

inline float randomFloat()
{
    return (float)(rand()) / (float)(RAND_MAX);
}

//Float and Int dense matrix generator
inline Matrix<float> matrix_Gen_Float(size_t r, size_t c) {
    std::vector<float> values(r * c);
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = randomFloat();
    }
    return Matrix<float>(r, c, values);
}

//Float and Int sparse matrix generator
inline Matrix<float> sparse_Matrix_Gen_Float(size_t r, size_t c, float sparsity) {
    if (sparsity < 0.0f || sparsity > 1.0f) {
        throw std::invalid_argument("Sparsity should be between 0.0 and 1.0.");}

    std::vector<float> values(r * c);
    float el;
    for (size_t i = 0; i < values.size(); i++) {
        if((el = randomFloat()) > sparsity){
            values[i] = el;
        } else {
            values[i] = 0;
        }
    }
    return Matrix<float>(r, c, values);
}

//Skewed sparse matrix generator (power-law/imbalanced rows)
inline Matrix<float> skewed_Sparse_Matrix_Gen_Float(size_t r, size_t c, float heavy_row_ratio, float heavy_density, float light_density) {
    if (heavy_row_ratio < 0.0f || heavy_row_ratio > 1.0f ||
        heavy_density < 0.0f || heavy_density > 1.0f ||
        light_density < 0.0f || light_density > 1.0f) {
        throw std::invalid_argument("Ratios and densities should be between 0.0 and 1.0.");
    }

    std::vector<float> values(r * c, 0.0f);
    size_t heavy_rows = static_cast<size_t>(r * heavy_row_ratio);
    for (size_t i = 0; i < r; ++i) {
        float density = (i < heavy_rows) ? heavy_density : light_density;
        for (size_t j = 0; j < c; ++j) {
            if (randomFloat() < density) {
                values[i * c + j] = randomFloat();
            }
        }
    }
    return Matrix<float>(r, c, values);
}
