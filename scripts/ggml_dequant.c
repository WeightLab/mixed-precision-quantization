// Dequantize every tensor of a GGUF with ggml's own row dequantizers (ggml_get_type_traits(type)->to_float), the code
// llama.cpp uses, and write them as float32, concatenated in the GGUF's tensor order, to OUT. Prints one line per
// tensor: index, name, type, element count. Ground truth for scripts/check_dequant.py (session H follow-up).
//
//   cc -O2 -I work/llama.cpp/ggml/include -c scripts/ggml_dequant.c -o work/ggml_dequant.o
//   c++ work/ggml_dequant.o work/llama.cpp/build/ggml/src/libggml-base.a -fopenmp -lm -lpthread -o work/ggml_dequant
//   work/ggml_dequant in.gguf out.f32
#include <stdio.h>
#include <stdlib.h>

#include "ggml.h"
#include "gguf.h"

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s in.gguf out.f32\n", argv[0]);
        return 2;
    }
    struct ggml_context * ctx = NULL;
    struct gguf_init_params p = {.no_alloc = false, .ctx = &ctx};
    struct gguf_context * g = gguf_init_from_file(argv[1], p);
    if (!g) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    FILE * out = fopen(argv[2], "wb");
    if (!out) {
        fprintf(stderr, "cannot write %s\n", argv[2]);
        return 1;
    }
    const int64_t n_t = gguf_get_n_tensors(g);
    for (int64_t i = 0; i < n_t; i++) {
        const char * name = gguf_get_tensor_name(g, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx, name);
        const int64_t n = ggml_nelements(t);
        const struct ggml_type_traits * tr = ggml_get_type_traits(t->type);
        float * y = malloc(sizeof(float) * n);
        if (t->type == GGML_TYPE_F32) {
            for (int64_t j = 0; j < n; j++) y[j] = ((const float *) t->data)[j];
        } else if (tr->to_float) {
            tr->to_float(t->data, y, n);
        } else {
            fprintf(stderr, "%s: no to_float for type %s\n", name, ggml_type_name(t->type));
            return 1;
        }
        fwrite(y, sizeof(float), n, out);
        free(y);
        printf("%lld %s %s %lld\n", (long long) i, name, ggml_type_name(t->type), (long long) n);
    }
    fclose(out);
    gguf_free(g);
    ggml_free(ctx);
    return 0;
}
