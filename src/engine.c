#include "engine.h"
#include <stdlib.h>
#include <string.h>
int tensor_init(Tensor *t, size_t rank, const size_t *shape) {
    if (!rank || rank > 4 || !shape || !t || t->data)
        return 0;
    Tensor v = {.rank = rank, .count = 1};
    for (size_t i = 0; i < rank; i++) {
        if (!shape[i] || v.count > SIZE_MAX / shape[i])
            return 0;
        v.shape[i] = shape[i];
        v.count *= shape[i];
    }
    if (v.count > SIZE_MAX / sizeof(float))
        return 0;
    v.data = calloc(v.count, sizeof(float));
    if (!v.data)
        return 0;
    *t = v;
    return 1;
}
void tensor_free(Tensor *t) {
    free(t->data);
    *t = (Tensor){0};
}
void workspace_free(Workspace *w) {
    tensor_free(&w->x);
    tensor_free(&w->h);
    tensor_free(&w->y);
}
int workspace_init(Workspace *w) {
    if (w->x.data || w->h.data || w->y.data)
        return 0;
    if (tensor_init(&w->x, 3, (size_t[]){BATCH, 28, 28}) &&
        tensor_init(&w->h, 2, (size_t[]){BATCH, H}) &&
        tensor_init(&w->y, 2, (size_t[]){BATCH, C}))
        return 1;
    workspace_free(w);
    return 0;
}
static void reference(Matrix a, Matrix b, float *out) {
    for (size_t i = 0; i < a.rows; i++)
        for (size_t j = 0; j < b.cols; j++) {
            float sum = 0;
            for (size_t k = 0; k < a.cols; k++)
                sum += a.data[i * a.cols + k] * b.data[k * b.cols + j];
            out[i * b.cols + j] = sum;
        }
}

static void contiguous(Matrix a, Matrix b, float *restrict out) {
    for (size_t i = 0; i < a.rows; i++) {
        float *r = out + i * b.cols;
        memset(r, 0, b.cols * sizeof *r);
        for (size_t k = 0; k < a.cols; k++) {
            float x = a.data[i * a.cols + k];
            const float *row = b.data + k * b.cols;
            for (size_t j = 0; j < b.cols; j++)
                r[j] += x * row[j];
        }
    }
}
int matmul(Matrix a, Matrix b, Tensor *t, Kernel mode) {
    if (!a.data || !b.data || !a.rows || !a.cols || !b.cols || a.cols != b.rows || !t ||
        !t->data || t->rank != 2 || t->shape[1] != b.cols || t->shape[0] < a.rows ||
        a.rows > t->count / b.cols || a.rows > SIZE_MAX / sizeof(float) / a.cols ||
        b.rows > SIZE_MAX / sizeof(float) / b.cols)
        return 0;
    if (mode == REFERENCE)
        reference(a, b, t->data);
    else if (mode == FAST)
        contiguous(a, b, t->data);
    else
        return 0;
    return 1;
}
int forward(const Model *m, Workspace *w, const uint8_t *pixels, size_t n, Kernel mode) {
    if (!m || !w || !pixels || !n || n > BATCH || !w->x.data || w->x.count < n * D)
        return 0;
    for (size_t i = 0; i < n * D; i++)
        w->x.data[i] = pixels[i] / 255.f;
    if (!matmul((Matrix){n, D, w->x.data}, (Matrix){D, H, m->w1}, &w->h, mode))
        return 0;
    for (size_t i = 0; i < n * H; i++) {
        float v = w->h.data[i] + m->b1[i % H];
        w->h.data[i] = v < 0 ? 0 : v;
    }
    if (!matmul((Matrix){n, H, w->h.data}, (Matrix){H, C, m->w2}, &w->y, mode))
        return 0;
    for (size_t i = 0; i < n; i++) {
        float *p = w->y.data + i * C;
        for (int j = 0; j < C; j++)
            p[j] += m->b2[j];
        if (!softmax(p, C))
            return 0;
    }
    return 1;
}
int argmax(const float *p) {
    int k = 0;
    for (int i = 1; i < C; i++)
        if (p[i] > p[k])
            k = i;
    return k;
}
