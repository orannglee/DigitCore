#include "core.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t seed = 2026;
static uint32_t rng(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static void init(float *w, int n, int fan) {
    for (int i = 0; i < n; i++)
        w[i] = ((float)rng() / 2147483648.f - 1) * sqrtf(6.f / fan);
}

static float step(Model *m, const uint8_t *x, int y, float rate) {
    float h[H], p[C];
    int idx[D], nz = 0;
    memcpy(h, m->b1, sizeof h);
    memcpy(p, m->b2, sizeof p);
    for (int i = 0; i < D; i++)
        if (x[i]) {
            idx[nz++] = i;
            float a = x[i] / 255.f;
            for (int k = 0; k < H; k++)
                h[k] += a * m->w1[i * H + k];
        }
    for (int k = 0; k < H; k++)
        if (h[k] > 0)
            for (int j = 0; j < C; j++)
                p[j] += h[k] * m->w2[k * C + j];
    if (!softmax(p, C))
        return NAN;
    float loss = -logf(fmaxf(p[y], 1e-30f));
    p[y] -= 1;
    for (int j = 0; j < C; j++)
        m->b2[j] -= rate * p[j];
    for (int k = 0; k < H; k++) {
        float g = 0;
        if (h[k] > 0)
            for (int j = 0; j < C; j++) {
                g += m->w2[k * C + j] * p[j];
                m->w2[k * C + j] -= rate * h[k] * p[j];
            }
        h[k] = rate * g;
        m->b1[k] -= h[k];
    }
    for (int t = 0; t < nz; t++) {
        int i = idx[t];
        float a = x[i] / 255.f;
        for (int k = 0; k < H; k++)
            m->w1[i * H + k] -= a * h[k];
    }
    return loss;
}
int main(void) {
    Dataset d = {0};
    static Model m;
    static size_t order[60000];
    if (!dataset_load(&d, "data/train-images-idx3-ubyte", "data/train-labels-idx1-ubyte") ||
        d.n != 60000) {
        dataset_free(&d);
        fprintf(stderr, "Need 60000 train samples: make data\n");
        return 1;
    }
    init(m.w1, D * H, D);
    init(m.w2, H * C, H);
    for (size_t i = 0; i < d.n; i++)
        order[i] = i;
    for (int e = 0; e < 7; e++) {
        for (size_t i = d.n - 1; i; i--) {
            size_t j = rng() % (i + 1), t = order[i];
            order[i] = order[j];
            order[j] = t;
        }
        double loss = 0;
        float lr = .04f / (1 + .5f * e);
        for (size_t i = 0; i < d.n; i++) {
            size_t t = order[i];
            loss += step(&m, d.pixels + t * D, d.labels[t], lr);
        }
        printf("epoch %d lr %.5f train loss %.6f\n", e + 1, lr, loss / d.n);
        fflush(stdout);
        if (!isfinite(loss)) {
            dataset_free(&d);
            return 1;
        }
    }
    dataset_free(&d);
    return !model_save(&m, "build/trained.bin");
}
