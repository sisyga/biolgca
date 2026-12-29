/* The alignment model of lgca_gpu.js for the processor: the same algorithm, random numbers and layout, written for this
 * model alone. So a comparison with the graphics card compares the hardware, not how general the code is.
 *
 *   gcc -O3 -march=native -fopenmp alignment.c -o alignment -lm          cl /O2 /arch:AVX2 /openmp alignment.c
 *   clang --target=wasm32 -O3 -msimd128 -nostdlib -Wl,--no-entry -DWASM alignment.c -o alignment.wasm
 *
 *   alignment                                      milliseconds per step for several lattices and numbers of threads
 *   alignment START WIDTH HEIGHT REFLECT BETA SEED STEPS OUT     runs one file of bytes
 */
typedef unsigned char u8;
typedef unsigned int u32;

static u8 sorted[64], bits_of[64];
static int first[8], flux[64][3]; /* flux: cells in directions 0, 1, 2 minus those in the opposite ones */
static float weight[128];         /* exp(-beta / 2 * d) */

static void tables(const float *w) {
    int at = 0;
    for (int d = 0; d < 128; d++) weight[d] = w[d];
    for (int s = 0; s < 64; s++) {
        int n = 0;
        for (int k = 0; k < 6; k++) n += s >> k & 1;
        bits_of[s] = (u8)n;
        for (int k = 0; k < 3; k++) flux[s][k] = (s >> k & 1) - (s >> (k + 3) & 1);
    }
    for (int n = 0; n < 7; n++) {
        first[n] = at;
        for (int s = 0; s < 64; s++) if (bits_of[s] == n) sorted[at++] = (u8)s;
    }
    first[7] = at;
}

static u32 pcg4d(u32 x, u32 y, u32 z, u32 w) {
    x = x * 1664525u + 1013904223u; y = y * 1664525u + 1013904223u; z = z * 1664525u + 1013904223u; w = w * 1664525u + 1013904223u;
    x += y * w; y += z * x; z += x * y; w += y * z;
    x ^= x >> 16; y ^= y >> 16; z ^= z >> 16; w ^= w >> 16;
    return x + y * w;
}

static void neighbours(int x, int y, int w, int h, int reflect, int *out) {
    int odd = y & 1;
    if (x > 0 && y > 0 && x + 1 < w && y + 1 < h) {
        int i = x + y * w;
        out[0] = i + 1; out[1] = i + w + 1 - odd; out[2] = i + w - odd; out[3] = i - 1; out[4] = i - w - odd; out[5] = i - w + 1 - odd;
        return;
    }
    int a[6], b[6];
    a[0] = x + 1; a[1] = a[5] = x + 1 - odd; a[2] = a[4] = x - odd; a[3] = x - 1;
    b[0] = b[3] = y; b[1] = b[2] = y + 1; b[4] = b[5] = y - 1;
    for (int k = 0; k < 6; k++) {
        if (a[k] >= 0 && b[k] >= 0 && a[k] < w && b[k] < h) out[k] = a[k] + b[k] * w;
        else out[k] = reflect ? -1 : (a[k] + w) % w + (b[k] + h) % h * w;
    }
}

static void interact(const u8 *old, u8 *new_, int y, int w, int h, int reflect, u32 seed, u32 step) {
    for (int x = 0; x < w; x++) {
        int here = x + y * w, s = old[here] & 63, n = bits_of[s], at[6], f0 = 0, f1 = 0, f2 = 0, score[20], top = -100000;
        if (n == 0 || n == 6) { new_[here] = (u8)s; continue; }
        neighbours(x, y, w, h, reflect, at);
        for (int k = 0; k < 6; k++) if (at[k] >= 0) {
            const int *g = flux[old[at[k]] & 63];
            f0 += g[0]; f1 += g[1]; f2 += g[2];
        }
        int a0 = 2 * f0 + f1 - f2, a1 = f0 + 2 * f1 + f2, a2 = f1 - f0 + 2 * f2, many = first[n + 1] - first[n];
        const u8 *set = sorted + first[n];
        for (int i = 0; i < many; i++) {
            const int *g = flux[set[i]];
            score[i] = g[0] * a0 + g[1] * a1 + g[2] * a2;
            if (score[i] > top) top = score[i];
        }
        float sums[20], total = 0;
        for (int i = 0; i < many; i++) sums[i] = total += weight[(top - score[i]) & 127];
        float u = (float)(pcg4d((u32)x, (u32)y, step, seed) >> 8) * 5.9604644775390625e-8f * total;
        int i = 0;
        for (int k = 0; k < many - 1; k++) i += u >= sums[k];
        new_[here] = set[i];
    }
}

static void propagate(const u8 *old, u8 *new_, int y, int w, int h, int reflect) {
    for (int x = 0; x < w; x++) {
        int here = x + y * w, s = 0, at[6];
        neighbours(x, y, w, h, reflect, at);
        for (int k = 0; k < 6; k++) {
            int i = at[(k + 3) % 6];
            s |= i >= 0 ? old[i] & 1 << k : (old[here] >> (k + 3) % 6 & 1) << k;
        }
        new_[here] = (u8)s;
    }
}

static void run(u8 *a, u8 *b, int w, int h, int reflect, u32 seed, int from, int steps, int threads) {
    int t, y;
    (void)threads;
#pragma omp parallel num_threads(threads) private(t, y)
    for (t = from; t < from + steps; t++) {
#pragma omp for schedule(static)
        for (y = 0; y < h; y++) interact(a, b, y, w, h, reflect, seed, (u32)t);
#pragma omp for schedule(static)
        for (y = 0; y < h; y++) propagate(b, a, y, w, h, reflect);
    }
}

#ifdef WASM
void *memcpy(void *to, const void *from, unsigned long n) { for (unsigned long i = 0; i < n; i++) ((volatile u8 *)to)[i] = ((const u8 *)from)[i]; return to; }
extern u8 __heap_base;
__attribute__((export_name("state"))) u8 *state(void) { return (u8 *)(((unsigned long)&__heap_base + 1023) & ~1023ul); }
__attribute__((export_name("weights"))) float *weights(void) { static float w[128]; return w; }
/* needs 2 * w * h + 1024 bytes from state() on */
__attribute__((export_name("run"))) void run_(int w, int h, int reflect, u32 seed, int from, int steps) {
    tables(weights());
    run(state(), state() + w * h, w, h, reflect, seed, from, steps, 1);
}
#else
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static void start(double beta) {
    float w[128];
    for (int d = 0; d < 128; d++) w[d] = (float)exp(-0.5 * beta * d);
    tables(w);
}

static int order(const void *a, const void *b) { return (*(double *)a > *(double *)b) - (*(double *)a < *(double *)b); }

int main(int argc, char **argv) {
    if (argc == 9) {
        int w = atoi(argv[2]), h = atoi(argv[3]);
        u8 *a = malloc(w * h), *b = malloc(w * h);
        FILE *f = fopen(argv[1], "rb");
        if (fread(a, 1, w * h, f) != (size_t)(w * h)) return 1;
        fclose(f);
        start(atof(argv[5]));
        run(a, b, w, h, atoi(argv[4]), (u32)atoi(argv[6]), 0, atoi(argv[7]), omp_get_max_threads());
        f = fopen(argv[8], "wb");
        fwrite(a, 1, w * h, f);
        fclose(f);
        return 0;
    }
    int sizes[] = {52, 100, 200, 500, 1000, 2000, 4000}, threads[] = {1, 2, 4, 8, 16};
    double densities[] = {0.5, 3.0};
    start(3.0);
    printf("size,density,threads,ms_per_step\n");
    for (int i = 0; i < 7; i++) for (int j = 0; j < 2; j++) {
        int n = sizes[i] * sizes[i], t = 0;
        u8 *a = malloc(n), *b = malloc(n);
        unsigned long long z = 1;
        for (int r = 0; r < n; r++) {
            a[r] = 0;
            for (int k = 0; k < 6; k++) {
                z = z * 6364136223846793005ull + 1442695040888963407ull;
                a[r] |= (u8)(((double)(z >> 33) / 2147483648.0 < densities[j] / 6) << k);
            }
        }
        run(a, b, sizes[i], sizes[i], 1, 1, 0, 30, omp_get_num_procs());
        t = 30;
        for (int m = 0; m < 5 && threads[m] <= omp_get_num_procs(); m++) {
            double times[5];
            int count = 1;
            double begin = omp_get_wtime();
            run(a, b, sizes[i], sizes[i], 1, 1, t++, 1, threads[m]);
            count = (int)(0.1 / (omp_get_wtime() - begin + 1e-6)) + 1;   /* 5 times about 0.1 s */
            if (count > 5000) count = 5000;
            for (int r = 0; r < 5; r++) {
                begin = omp_get_wtime();
                run(a, b, sizes[i], sizes[i], 1, 1, t, count, threads[m]);
                times[r] = (omp_get_wtime() - begin) * 1000 / count;
                t += count;
            }
            qsort(times, 5, sizeof(double), order);
            printf("%dx%d,%.1f,%d,%.4f\n", sizes[i], sizes[i], densities[j], threads[m], times[2]);
            fflush(stdout);
        }
        free(a); free(b);
    }
    return 0;
}
#endif
