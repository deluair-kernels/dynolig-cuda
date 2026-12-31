#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { N = 16384, M = 2048 };
static double rows[N][4], grid[M][3], out[M];
struct range { int begin, end; };

static void *score(void *arg) {
    struct range r = *(struct range *)arg;
    for (int base = r.begin; base < r.end; base += 32) {
        int end = base + 32 < r.end ? base + 32 : r.end;
        for (int i = base; i < end; ++i) out[i] = 0;
        for (int j = 0; j < N; j += 256) {
            for (int i = base; i < end; ++i) {
                double lane[8] = {0};
                for (int h = j; h < j+256; h += 8) {
                    for (int a = 0; a < 8; ++a) {
                        const double *x = rows[h+a], *b = grid[i];
                        double y = x[0]*b[0]+x[1]*b[1]+x[2]*b[2]+x[3];
                        double v = y < 0 ? y : 0;
                        lane[a] += v*v;
                    }
                }
                double total = 0;
                for (int a = 0; a < 8; ++a) total += lane[a];
                out[i] += total;
            }
        }
    }
    return NULL;
}

static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return t.tv_sec + t.tv_nsec*1e-9;
}
static double lattice(int i, int m, int width) {
    int r = i/width, j = i%width+1;
    int x = (r%127+j*(r/127%127)+j*j*(r/16129))*(m+j)+j*m;
    return (x%127-63)/64.0;
}
int main(int argc, char **argv) {
    if (argc != 2) return 1;
    int threads = atoi(argv[1]);
    if (threads < 1 || threads > 64) return 1;
    for (int i = 0; i < N*4; ++i) rows[i/4][i%4] = lattice(i,37,4);
    for (int i = 0; i < M*3; ++i) grid[i/3][i%3] = lattice(i,19,3);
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
        double elapsed = now()-start, sum = 0;
        for (int i = 0; i < M; ++i) sum += out[i];
        if (run) printf("%.17g %.17g\n",elapsed,sum);
    }
    for (int i = 0; i < M; ++i) printf("%.17g\n",out[i]);
}
