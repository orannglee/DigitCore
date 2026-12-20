#include "engine.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static void matrices(void) {
    Tensor t = {0};
    assert(!tensor_init(&t, 2, (size_t[]){SIZE_MAX, 2}));
    assert(!tensor_init(&t, 1, (size_t[]){SIZE_MAX}));
    assert(!tensor_init(&t, 2, (size_t[]){2, 0}));
    assert(tensor_init(&t, 2, (size_t[]){2, 2}));
    Matrix a = {2, 3, (float[]){1, 2, 3, 4, 5, 6}}, b = {3, 2, (float[]){1, 2, 3, 4, 5, 6}};
    float expected[] = {22, 28, 49, 64};
    assert(!matmul(a, a, &t, FAST));
    assert(!matmul(b, (Matrix){2, 2, expected}, &t, FAST));
    for (int k = 0; k < 2; k++) {
        assert(matmul(a, b, &t, k));
        assert(!memcmp(t.data, expected, sizeof expected));
    }
    tensor_free(&t);
    tensor_free(&t);
    assert(!t.data);
    puts("PASS  tensor bounds, ownership, 2x3 * 3x2, shape rejection");
}
static void probabilities(void) {
    float x[] = {10000, 9999, 10000};
    assert(softmax(x, 3) && fabsf(x[0] + x[1] + x[2] - 1) < 1e-6f && x[0] == x[2] &&
           x[1] < x[0]);
    assert(!softmax((float[]){NAN}, 1));
    assert(!softmax(x, 0));
    puts("PASS  stable softmax, NaN and empty input");
}
static void broken_files(void) {
    static Model m;
    Dataset d = {0};
    assert(!model_load(&m, "samples/images.idx"));
    assert(!dataset_load(&d, "samples/labels.idx", "samples/images.idx"));
    const char *path = "build/bad.tmp";
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("DC01\020\003\100\012", 1, 8, f) == 8);
    assert(fclose(f) == 0);
    assert(!model_load(&m, path));
    m.b1[0] = NAN;
    assert(model_save(&m, path));
    assert(!model_load(&m, path));
    m.b1[0] = 0;
    assert(model_save(&m, path));
    f = fopen(path, "ab");
    assert(f);
    fputc(1, f);
    fclose(f);
    assert(!model_load(&m, path));
    f = fopen(path, "wb");
    assert(f);
    unsigned char labels[40] = {0, 0, 8, 1, 0, 0, 0, 32, 10};
    fwrite(labels, 1, sizeof labels, f);
    fclose(f);
    assert(!dataset_load(&d, "samples/images.idx", path));
    remove(path);
    puts("PASS  corrupt IDX, invalid label, truncated/NaN/oversized weights");
}
int main(int argc, char **argv) {
    (void)argv;
    matrices();
    probabilities();
    broken_files();
    static Model m;
    Dataset d = {0};
    Workspace w = {0};
    assert(model_load(&m, "model.bin") && workspace_init(&w));
    assert(dataset_load(&d, argc == 1 ? "samples/images.idx" : "data/t10k-images-idx3-ubyte",
                        argc == 1 ? "samples/labels.idx" : "data/t10k-labels-idx1-ubyte"));
    assert(d.n == (argc == 1 ? 32 : 10000));
    assert(!forward(&m, &w, d.pixels, 0, FAST) &&
           !forward(&m, &w, d.pixels, BATCH + 1, FAST));
    size_t hits = 0;
    float err = 0;
    for (size_t i = 0; i < d.n; i += BATCH) {
        size_t n = d.n - i < BATCH ? d.n - i : BATCH;
        float ref[BATCH * C];
        assert(forward(&m, &w, d.pixels + D * i, n, REFERENCE));
        memcpy(ref, w.y.data, n * C * sizeof(float));
        assert(forward(&m, &w, d.pixels + D * i, n, FAST));
        for (size_t j = 0; j < n; j++) {
            float *p = w.y.data + C * j;
            assert(argmax(p) == argmax(ref + C * j));
            hits += argmax(p) == d.labels[i + j];
            for (int k = 0; k < C; k++)
                err = fmaxf(err, fabsf(p[k] - ref[C * j + k]));
        }
    }
    assert(err <= 1e-5f && hits * 100 >= 90 * d.n);
    printf("PASS  %zu images, identical classes, max error %.8g, %zu correct\n", d.n, err,
           hits);
    dataset_free(&d);
    workspace_free(&w);
    return 0;
}
