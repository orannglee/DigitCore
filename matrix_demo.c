#include "engine.h"
#include <stdio.h>

static void show(const char *title, Matrix m) {
    printf("\n%s (%zu x %zu)\n", title, m.rows, m.cols);
    for (size_t i = 0; i < m.rows; ++i) {
        printf("[");
        for (size_t j = 0; j < m.cols; ++j)
            printf("%5g", m.data[i*m.cols+j]);
        puts(" ]");
    }
}

int main(void) {
    const float a[] = {1,2,3, 4,5,6};
    const float b[] = {7,8, 9,10, 11,12};
    const float expected[] = {58,64,139,154};
    Matrix A = {2,3,a}, B = {3,2,b};
    Tensor result = {0};
    size_t shape[] = {A.rows, B.cols};
    if (!tensor_init(&result, 2, shape)) return 1;
    show("A", A);
    show("B", B);
    printf("\nRow 1 x column 1: %g*%g + %g*%g + %g*%g = %g\n",
           a[0], b[0], a[1], b[2], a[2], b[4],
           a[0]*b[0]+a[1]*b[2]+a[2]*b[4]);
    const Kernel modes[] = {REFERENCE, FAST};
    const char *names[] = {"A x B  |  reference i-j-k", "A x B  |  fast i-k-j"};
    int ok = 1;
    for (int k = 0; k < 2; ++k) {
        for (size_t i = 0; i < result.count; ++i) result.data[i] = -1;
        if (!matmul(A,B,&result,modes[k])) { ok = 0; break; }
        show(names[k], (Matrix){A.rows,B.cols,result.data});
        for (size_t i = 0; i < result.count; ++i)
            if (result.data[i] != expected[i]) ok = 0;
    }
    tensor_free(&result);
    puts(ok ? "\nPASS: both kernels match the expected product." : "\nFAIL");
    return !ok;
}
