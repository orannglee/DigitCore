#ifndef ENGINE_H
#define ENGINE_H
#include "core.h"
typedef struct {
    size_t rank, shape[4], count;
    float *data;
} Tensor;
typedef struct {
    size_t rows, cols;
    const float *data;
} Matrix;
typedef struct {
    Tensor x, h, y;
} Workspace;
typedef enum { REFERENCE, FAST } Kernel;
int tensor_init(Tensor *t, size_t rank, const size_t *shape);
void tensor_free(Tensor *t);
int workspace_init(Workspace *w);
void workspace_free(Workspace *w);
int matmul(Matrix a, Matrix b, Tensor *dst, Kernel mode);
int forward(const Model *m, Workspace *w, const uint8_t *pixels, size_t n, Kernel mode);
int argmax(const float *p);
#endif
