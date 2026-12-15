#include "Matrix.h"
#include <cstdlib>
#include <vector>

float randomFloat()
{
    return (float)(rand()) / (float)(RAND_MAX);
}

//Float and Int dense matrix generator
Matrix<float> matrix_Gen_Float(size_t r, size_t c) {
    std::vector<float> values(r * c);
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = randomFloat();
    }
    return Matrix<float>(r, c, values);
}

Matrix<int> matrix_Gen_Int(size_t r, size_t c) {
    std::vector<int> values(r * c);
    for (size_t i = 0; i++; i <= values.size()) {
        values[i] = rand() % 100;
    }
    return Matrix<int>(r, c, values);
}

//Float and Int sparse matrix generator
Matrix<float> sparse_Matrix_Gen_Float(size_t r, size_t c, float sparsity) {
    std::vector<float> values(r * c);
    int el;
    for (size_t i = 0; i < values.size(); i++) {
        if((el = randomFloat()) > sparsity){
            values[i] = el;
        } else {
            values[i] = 0;
        }
    }
    return Matrix<float>(r, c, values);
}

Matrix<int> sparse_Matrix_Gen_Int(size_t r, size_t c, float sparsity) {
    std::vector<int> values(r * c);
    int el;
    for (size_t i = 0; i < values.size(); i++) {
        if((el = rand() % 100) > sparsity){
            values[i] = el;
        } else {
            values[i] = 0;
        }
    }
    return Matrix<int>(r, c, values);
}