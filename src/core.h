#ifndef CORE_H
#define CORE_H
#include <stddef.h>
#include <stdint.h>
enum { D = 784, H = 64, C = 10, BATCH = 64 };
typedef struct {
    size_t n;
    uint8_t *pixels, *labels;
} Dataset;
typedef struct {
    float w1[D * H], b1[H], w2[H * C], b2[C];
} Model;
int dataset_load(Dataset *out, const char *images, const char *labels);
void dataset_free(Dataset *data);
int model_load(Model *out, const char *path);
int model_save(const Model *m, const char *path);
int softmax(float *x, size_t n);
#endif
