#include "core.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "binary32 required");

static uint32_t be(FILE *f) {
    uint8_t b[4];
    if (fread(b, 1, 4, f) != 4)
        return 0;
    return (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | b[3];
}
static int end(FILE *f) { return fgetc(f) == EOF && !ferror(f); }
void dataset_free(Dataset *d) {
    free(d->pixels);
    free(d->labels);
    *d = (Dataset){0};
}
int dataset_load(Dataset *out, const char *x, const char *y) {
    FILE *a = fopen(x, "rb"), *b = fopen(y, "rb");
    Dataset d = {0};
    int ok = 0;
    if (!a || !b || be(a) != 2051 || be(b) != 2049)
        goto done;
    d.n = be(a);
    if (!d.n || d.n > 60000 || d.n != be(b) || be(a) != 28 || be(a) != 28)
        goto done;
    d.pixels = malloc(d.n * D);
    d.labels = malloc(d.n);
    if (!d.pixels || !d.labels || fread(d.pixels, D, d.n, a) != d.n ||
        fread(d.labels, 1, d.n, b) != d.n || !end(a) || !end(b))
        goto done;
    for (size_t i = 0; i < d.n; i++)
        if (d.labels[i] >= C)
            goto done;
    *out = d;
    ok = 1;
done:
    if (!ok)
        dataset_free(&d);
    if (a)
        fclose(a);
    if (b)
        fclose(b);
    return ok;
}
static const unsigned char header[] = {'D', 'C', '0', '1', D % 256, D / 256, H, C};
static int little(void) {
    uint16_t v = 1;
    return *(unsigned char *)&v == 1;
}
static int block(FILE *f, float *p, size_t n) {
    if (fread(p, sizeof(float), n, f) != n)
        return 0;
    for (size_t i = 0; i < n; i++)
        if (!isfinite(p[i]))
            return 0;
    return 1;
}
int model_load(Model *out, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    unsigned char h[sizeof header];
    Model *m = malloc(sizeof *m);
    int ok = m && little() && fread(h, 1, sizeof h, f) == sizeof h &&
             !memcmp(h, header, sizeof h) && block(f, m->w1, D * H) && block(f, m->b1, H) &&
             block(f, m->w2, H * C) && block(f, m->b2, C) && end(f);
    if (ok)
        *out = *m;
    free(m);
    fclose(f);
    return ok;
}
int model_save(const Model *m, const char *path) {
    if (!little())
        return 0;
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    int ok = fwrite(header, 1, sizeof header, f) == sizeof header &&
             fwrite(m->w1, sizeof m->w1, 1, f) && fwrite(m->b1, sizeof m->b1, 1, f) &&
             fwrite(m->w2, sizeof m->w2, 1, f) && fwrite(m->b2, sizeof m->b2, 1, f);
    return fclose(f) == 0 && ok;
}
int softmax(float *x, size_t n) {
    if (!n)
        return 0;
    float max = x[0], sum = 0;
    for (size_t j = 0; j < n; j++) {
        if (!isfinite(x[j]))
            return 0;
        if (x[j] > max)
            max = x[j];
    }
    for (size_t j = 0; j < n; j++) {
        x[j] = expf(x[j] - max);
        sum += x[j];
    }
    for (size_t j = 0; j < n; j++)
        x[j] /= sum;
    return 1;
}
