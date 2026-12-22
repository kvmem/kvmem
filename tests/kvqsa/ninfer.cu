#include "models/muse_glimmer/kernels.h"
#include "models/muse_glimmer/kvqsa.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>
using namespace ninfer::models::muse_glimmer;
void ck(cudaError_t e) {
  if (e) {
    puts(cudaGetErrorString(e));
    exit(2);
  }
}
template <class T> T *mem(int n) {
  T *p;
  ck(cudaMallocManaged(&p, n * sizeof(T)));
  ck(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}
// x[t] is one-hot at coordinate t. Indexing columns gives an independent
// projection reference without a CPU GEMM or calls to the CUDA router.
static void check_selection(int layer, const std::set<int> &selected) {
  auto read = [&](const char *name, size_t n) {
    std::vector<float> a(n);
    std::ifstream f("weights/" + std::to_string(layer) + "-" + name + ".f32",
                    std::ios::binary);
    if (!f.read((char *)a.data(), n * sizeof(float)))
      exit(6);
    return a;
  };
  constexpr int D = 128, H = 6656;
  auto k = read("key", D * H), q = read("query", 4 * D * H);
  auto kn = read("key_norm", D), qn = read("query_norm", D);
  auto norm = [](float *row, const float *gamma) {
    double ss = 0;
    for (int j = 0; j < D; j++)
      ss += double(row[j]) * row[j];
    for (int j = 0; j < D; j++)
      row[j] = row[j] * gamma[j] / sqrt(ss / D + 1e-5);
  };
  float query[4][D];
  for (int h = 0; h < 4; h++) {
    for (int j = 0; j < D; j++)
      query[h][j] = q[(h * D + j) * H + 4096];
    norm(query[h], qn.data());
  }
  double low = INFINITY, high = -INFINITY;
  for (int b = 0; b < 1024; b++) {
    float key[D] = {};
    for (int j = 0; j < D; j++)
      for (int z = 0; z < 4; z++)
        key[j] += float(half(k[j * H + b * 4 + z])) * .25f;
    norm(key, kn.data());
    double score = 0;
    for (auto &head : query) {
      double dot = 0;
      for (int j = 0; j < D; j++)
        dot += float(half(key[j])) * head[j];
      score += std::max(0., dot);
    }
    if (selected.count(b))
      low = std::min(low, score);
    else
      high = std::max(high, score);
  }
  if (!(high <= low + 0.001 * std::max(1., fabs(low)))) {
    fprintf(stderr, "layer %d selected min=%g excluded max=%g\n", layer, low,
            high);
    exit(7);
  }
}
int main(int argc, char **argv) {
  const int N = 4112, D = 128, H = 6656;
  cudaStream_t st;
  ck(cudaStreamCreate(&st));
  BlockRouter r(N, 512, 2048, 0, 1e-5f, st);
  int layers = argc > 1 ? 13 : 1;
  for (int i = 0; i < layers; i++)
    r.load(3 + i * 4, "weights");
  auto x = mem<__nv_bfloat16>(H * N);
  auto pos = mem<int>(N);
  auto v = mem<half>(N * D);
  auto k = mem<half>(N * D);
  kernels::DecodeAttentionArgs a;
  a.q = mem<float>(16 * D);
  a.gate = mem<float>(16 * D);
  a.out = mem<__nv_bfloat16>(16 * D);
  a.k_cache = k;
  a.v_cache = v;
  a.batch = 1;
  a.kv_heads = 1;
  a.query_heads = 16;
  a.splits = 16;
  a.scale = 1.f / sqrtf(D);
  a.sequences = pos;
  a.partial = mem<float>(kernels::decode_attention_workspace_floats(1, 16, 16));
  ck(cudaDeviceSynchronize());
  std::mt19937 gen(17);
  for (int i = 0; i < N; i++) {
    pos[i] = i;
    for (int j = 0; j < D; j++)
      v[i * D + j] = float(int(gen() % 257) - 128) / 128;
  }
  for (int i = 0; i < N; i++)
    x[i * H + i] = 1.f;
  for (int l = 3; l < layers * 4; l += 4) {
    for (int start = 0; start < 4096; start += 512)
      r.run(l, x + start * H, 512, pos + start, false);
    for (int t : {1023, 4096, 4097, 4098, 4099, 4100}) {
      a.route = r.run(l, x + t * H, 1, pos + t, true);
      a.positions = pos + t;
      kernels::decode_attention(a, st);
      ck(cudaStreamSynchronize(st));
      int ids[513];
      ck(cudaMemcpy(ids, a.route, sizeof(ids), cudaMemcpyDeviceToHost));
      int n = std::min(512, t / 4);
      std::set<int> seen;
      if (ids[0] != 4 * n + t % 4 + 1)
        return 3;
      for (int i = 1; i <= n; i++)
        if (ids[i] < 0 || ids[i] >= t / 4 || !seen.insert(ids[i]).second)
          return 4;
      if (t == 4096)
        check_selection(l, seen);
      for (int j = 0; j < D; j++) {
        double sum = 0;
        for (int b : seen)
          for (int z = 0; z < 4; z++)
            sum += float(v[(b * 4 + z) * D + j]);
        for (int i = t / 4 * 4; i <= t; i++)
          sum += float(v[i * D + j]);
        for (int h = 0; h < 16; h++)
          if (!(fabs(float(a.out[h * D + j]) - sum / ids[0] * .5) < .0003))
            return 5;
      }
      if (t == 4100)
        printf("layer %d: first=%d kept=%d reference OK\n", l, ids[1], ids[0]);
    }
  }
  puts("PASS");
}
