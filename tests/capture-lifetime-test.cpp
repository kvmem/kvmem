// A query capture can extend an intermediate's lifetime without changing graph size.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

int main() {
    auto * ctx = ggml_init({1 << 20, nullptr, true});
    auto * graph = ggml_new_graph(ctx);
    auto * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    auto * query = ggml_scale(ctx, input, 2.0f);
    auto * next = ggml_scale(ctx, query, 3.0f);
    ggml_build_forward_expand(graph, next);

    auto * alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    const bool reserved = ggml_gallocr_reserve(alloc, graph);
    ggml_set_output(query);
    const bool ok = reserved && ggml_gallocr_alloc_graph(alloc, graph) &&
                    query->data && next->data && query->data != next->data;
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return ok ? 0 : 1;
}
