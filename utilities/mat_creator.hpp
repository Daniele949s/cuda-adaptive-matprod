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

inline Matrix<int> matrix_Gen_Int(size_t r, size_t c) {
    std::vector<int> values(r * c);
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = rand() % 100;
    }
    return Matrix<int>(r, c, values);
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

inline Matrix<int> sparse_Matrix_Gen_Int(size_t r, size_t c, float sparsity) {
    if (sparsity < 0.0f || sparsity > 1.0f){
      throw std::invalid_argument("Sparsity should be between 0.0 and 1.0.");}

    std::vector<int> values(r * c);
    for (size_t i = 0; i < values.size(); i++) {
        if(randomFloat() > sparsity){
            values[i] = (rand() % 99) + 1;
        } else {
            values[i] = 0;
        }
    }
    return Matrix<int>(r, c, values);
}