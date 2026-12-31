#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { N = 110578, M = 1024 };
static double rows[4][N], grid[M][3], out[M], first[M];
struct range { int begin, end; };

static void *score(void *arg) {
    struct range r = *(struct range *)arg;
    for (int base = r.begin; base < r.end; base += 8) {
        int width = base + 8 < r.end ? 8 : r.end - base;
        double beta[3][8] = {0};
        for (int i = 0; i < width; ++i) {
            out[base+i] = 0;
            for (int k = 0; k < 3; ++k) beta[k][i] = grid[base+i][k];
        }
        int shared = 1;
        for (int i = 1; i < width; ++i)
            shared &= beta[0][i] == beta[0][0] && beta[1][i] == beta[1][0];
        for (int j = 0; j < N; j += 512) {
            int stop = j + 512 < N ? j + 512 : N;
            double lane[8] = {0};
            if (shared) {
                for (int t = j; t < stop; ++t) {
                    double offset = fma(rows[0][t], beta[0][0],
                                        fma(rows[1][t], beta[1][0], rows[3][t]));
                    for (int i = 0; i < 8; ++i) {
                        double v = fmin(fma(rows[2][t], beta[2][i], offset), 0.);
                        lane[i] = fma(v, v, lane[i]);
                    }
                }
            } else {
                for (int t = j; t < stop; ++t) {
                    for (int i = 0; i < 8; ++i) {
                        double offset = fma(rows[0][t], beta[0][i],
                                            fma(rows[1][t], beta[1][i], rows[3][t]));
                        double v = fmin(fma(rows[2][t], beta[2][i], offset), 0.);
                        lane[i] = fma(v, v, lane[i]);
                    }
                }
            }
            for (int i = 0; i < width; ++i) out[base+i] += lane[i];
        }
    }
    return NULL;
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + t.tv_nsec*1e-9;
}
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int threads = atoi(argv[1]);
    if (threads < 1 || threads > 64) return 1;
    FILE *file = fopen("target/benchmark.f64", "rb");
    if (!file || fread(rows, sizeof rows, 1, file)!=1 ||
        fread(grid, sizeof grid, 1, file)!=1 || fgetc(file)!=EOF) return 1;
    fclose(file);
    pthread_t ids[64];
    struct range ranges[64];
    int block = (M+threads-1)/threads;
    for (int run = 0; run < 10; ++run) {
        double start = now();
        for (int i = 0; i < threads; ++i) {
            int end = (i+1)*block;
            ranges[i] = (struct range){i*block, end<M ? end : M};
            if (pthread_create(&ids[i],NULL,score,&ranges[i])) abort();
        }
        for (int i = 0; i < threads; ++i)
            if (pthread_join(ids[i],NULL)) abort();
        double elapsed = now()-start;
        if (!run) memcpy(first, out, sizeof out);
        else {
            if (memcmp(first, out, sizeof out)) abort();
            printf("%.17g\n",1000*elapsed);
        }
    }
    for (int i = 0; i < M; ++i) printf("%.17g\n",out[i]);
}
