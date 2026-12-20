#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static void show(const uint8_t *x) {
    const char scale[] = " .:-=+*#%@";
    for (int i = 0; i < D; i += 56) {
        for (int j = 0; j < 28; j++)
            putchar(scale[(x[i + j] + x[i + j + 28]) * 9 / 510]);
        putchar('\n');
    }
}
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        abort();
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
static double run(const Model *m, Workspace *w, const uint8_t *x, Kernel k) {
    double start = now();
    for (int i = 0; i < 10; i++)
        if (!forward(m, w, x, BATCH, k))
            return -1;
    return (now() - start) * 100;
}
static int cmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}
static int bench(const Model *m, Workspace *w, Dataset d) {
    if (d.n < BATCH)
        return 0;
    float ref[BATCH * C];
    float err = 0;
    if (!forward(m, w, d.pixels, BATCH, REFERENCE))
        return 0;
    memcpy(ref, w->y.data, sizeof ref);
    if (!forward(m, w, d.pixels, BATCH, FAST))
        return 0;
    for (int i = 0; i < BATCH * C; i++)
        err = fmaxf(err, fabsf(ref[i] - w->y.data[i]));
    printf("batch=%d  max probability error=%.8g\n", BATCH, err);
    if (err > 1e-5f)
        return 0;
    double a[7], b[7];
    for (int i = 0; i < 7; i++) {
        double first = run(m, w, d.pixels, i % 2 ? FAST : REFERENCE);
        double second = run(m, w, d.pixels, i % 2 ? REFERENCE : FAST);
        if (first <= 0 || second <= 0)
            return 0;
        a[i] = i % 2 ? second : first;
        b[i] = i % 2 ? first : second;
    }
    qsort(a, 7, sizeof *a, cmp);
    qsort(b, 7, sizeof *b, cmp);
    printf("reference i-j-k: %.4f ms/batch\nfast      i-k-j: %.4f ms/batch\nspeedup: %.2fx\n",
           a[3], b[3], a[3] / b[3]);
    return 1;
}
static int eval(const Model *m, Workspace *w, Dataset d, Kernel k) {
    size_t cm[C][C] = {{0}}, hits = 0;
    double start = now();
    for (size_t i = 0; i < d.n; i += BATCH) {
        size_t n = d.n - i < BATCH ? d.n - i : BATCH;
        if (!forward(m, w, d.pixels + i * D, n, k))
            return 0;
        for (size_t j = 0; j < n; j++) {
            int y = d.labels[i + j], pred = argmax(w->y.data + j * C);
            cm[y][pred]++;
            hits += y == pred;
        }
    }
    double elapsed = now() - start;
    printf("true / pred    0    1    2    3    4    5    6    7    8    9\n");
    for (int i = 0; i < C; i++) {
        printf("%10d ", i);
        for (int j = 0; j < C; j++)
            printf("%5zu", cm[i][j]);
        putchar('\n');
    }
    printf("accuracy: %zu/%zu = %.2f%%   time: %.3f s\n", hits, d.n, 100. * hits / d.n,
           elapsed);
    return 1;
}
int main(int argc, char **argv) {
    static Model m;
    Dataset d = {0};
    Workspace w = {0};
    int ok = 0;
    if (argc != 5 && argc != 6) {
        fprintf(stderr, "Usage: %s MODEL IMAGES LABELS eval|ref|bench|show [INDEX]\n",
                argv[0]);
        return 2;
    }
    if (!model_load(&m, argv[1])) {
        fprintf(stderr, "Invalid or missing DC01 model\n");
        return 1;
    }
    if (!dataset_load(&d, argv[2], argv[3])) {
        fprintf(stderr, "Invalid or missing IDX pair\n");
        return 1;
    }
    if (!workspace_init(&w))
        goto done;
    if (argc == 5 && !strcmp(argv[4], "bench"))
        ok = bench(&m, &w, d);
    else if (argc == 5 && (!strcmp(argv[4], "eval") || !strcmp(argv[4], "ref")))
        ok = eval(&m, &w, d, !strcmp(argv[4], "ref") ? REFERENCE : FAST);
    else if (argc == 6 && !strcmp(argv[4], "show")) {
        char *end;
        unsigned long i = strtoul(argv[5], &end, 10);
        if (*end || end == argv[5] || *argv[5] == '-' || i >= d.n)
            goto done;
        const uint8_t *x = d.pixels + i * D;
        if (!forward(&m, &w, x, 1, FAST))
            goto done;
        int p = argmax(w.y.data);
        show(x);
        printf("sample %lu | label %d | prediction %d | %.3f%%\n", i, d.labels[i], p,
               100. * w.y.data[p]);
        ok = 1;
    }
done:
    workspace_free(&w);
    dataset_free(&d);
    if (!ok)
        fprintf(stderr, "Check mode, index, input size or numerical range\n");
    return !ok;
}
