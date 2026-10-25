// Quantizes float32 values with ggml's own quantizer and dequantizes them with ggml's own
// to_float, as ground truth for test_act_floor_twin.py (2026-10-25).
// Usage: ggml_roundtrip TYPE IN_F32 N_ROWS ROW_LEN OUT_QUANT OUT_F32
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include "ggml.h"
#include "ggml-cpu.h"
int main(int argc, char **argv) {
    if (argc != 7) { fprintf(stderr, "usage\n"); return 2; }
    enum ggml_type t = GGML_TYPE_COUNT;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const char *n = ggml_type_name((enum ggml_type) i);
        if (n && strcasecmp(n, argv[1]) == 0) { t = (enum ggml_type) i; break; }
    }
    if (t == GGML_TYPE_COUNT) { fprintf(stderr, "unknown type %s\n", argv[1]); return 2; }
    long nrows = atol(argv[3]), ncols = atol(argv[4]);
    size_t n = (size_t) nrows * ncols;
    float *x = malloc(n * 4), *y = malloc(n * 4);
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(x, 4, n, f) != n) { fprintf(stderr, "read\n"); return 1; }
    fclose(f);
    ggml_cpu_init();
    size_t qsize = ggml_row_size(t, ncols) * nrows;
    void *q = malloc(qsize);
    ggml_quantize_chunk(t, x, q, 0, nrows, ncols, NULL);
    ggml_get_type_traits(t)->to_float(q, y, n);
    f = fopen(argv[5], "wb"); fwrite(q, 1, qsize, f); fclose(f);
    f = fopen(argv[6], "wb"); fwrite(y, 4, n, f); fclose(f);
    return 0;
}
