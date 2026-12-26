#include "kvserve/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace kvserve {
namespace {

constexpr float kEps = 1e-8f;

inline int8_t clip_int8(int v) {
  if (v > 127) return 127;
  if (v < -127) return -127;
  return static_cast<int8_t>(v);
}

inline int clip_int4(int v) {
  if (v > 7) return 7;
  if (v < -7) return -7;
  return v;
}

inline uint8_t pack_nibble_pair(int q0, int q1) {
  const uint8_t lo = static_cast<uint8_t>(q0 & 0x0F);
  const uint8_t hi = static_cast<uint8_t>(q1 & 0x0F);
  return static_cast<uint8_t>(lo | (hi << 4));
}

inline int unpack_nibble(uint8_t packed, bool high) {
  int n = high ? ((packed >> 4) & 0x0F) : (packed & 0x0F);
  // Sign-extend 4-bit two's complement.
  if (n >= 8) {
    n -= 16;
  }
  return n;
}

float hsum_avx2(
#if defined(__AVX2__)
    __m256 v
#else
    float v
#endif
) {
#if defined(__AVX2__)
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 sum = _mm_add_ps(lo, hi);
  sum = _mm_hadd_ps(sum, sum);
  sum = _mm_hadd_ps(sum, sum);
  return _mm_cvtss_f32(sum);
#else
  return v;
#endif
}

float dot_f32_i8(const float* x, const int8_t* q, int64_t n) {
  int64_t i = 0;
  float acc = 0.0f;
#if defined(__AVX2__)
  __m256 vacc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    const __m256 xv = _mm256_loadu_ps(x + i);
    const __m128i q8 =
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
    const __m256 qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
    vacc = _mm256_fmadd_ps(xv, qv, vacc);
  }
  acc = hsum_avx2(vacc);
#endif
  for (; i < n; ++i) {
    acc += x[i] * static_cast<float>(q[i]);
  }
  return acc;
}

float dot_f32_f32(const float* a, const float* b, int64_t n) {
  int64_t i = 0;
  float acc = 0.0f;
#if defined(__AVX2__)
  __m256 vacc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    vacc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), vacc);
  }
  acc = hsum_avx2(vacc);
#endif
  for (; i < n; ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

}  // namespace

Int8Tensor quantize_int8_per_channel(const float* weight, int64_t out_features,
                                     int64_t in_features) {
  if (out_features <= 0 || in_features <= 0) {
    throw std::invalid_argument("INT8 quantize: features must be positive");
  }
  Int8Tensor t;
  t.out_features = out_features;
  t.in_features = in_features;
  t.q.resize(static_cast<size_t>(out_features * in_features));
  t.scales.resize(static_cast<size_t>(out_features));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < out_features; ++o) {
    const float* row = weight + o * in_features;
    float amax = 0.0f;
    for (int64_t i = 0; i < in_features; ++i) {
      amax = std::max(amax, std::fabs(row[i]));
    }
    const float scale = std::max(amax / 127.0f, kEps);
    t.scales[static_cast<size_t>(o)] = scale;
    const float inv = 1.0f / scale;
    int8_t* qrow = t.q.data() + o * in_features;
    for (int64_t i = 0; i < in_features; ++i) {
      const int qi = static_cast<int>(std::nearbyint(row[i] * inv));
      qrow[i] = clip_int8(qi);
    }
  }
  return t;
}

void dequantize_int8(const Int8Tensor& tensor, float* out_weight) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < tensor.out_features; ++o) {
    const float scale = tensor.scales[static_cast<size_t>(o)];
    const int8_t* qrow = tensor.q.data() + o * tensor.in_features;
    float* wrow = out_weight + o * tensor.in_features;
    for (int64_t i = 0; i < tensor.in_features; ++i) {
      wrow[i] = static_cast<float>(qrow[i]) * scale;
    }
  }
}

void gemm_int8(const float* x, const Int8Tensor& weight, float* y,
               int64_t batch) {
  if (batch < 0) {
    throw std::invalid_argument("batch must be non-negative");
  }
  const int64_t out_f = weight.out_features;
  const int64_t in_f = weight.in_features;
  for (int64_t b = 0; b < batch; ++b) {
    const float* xrow = x + b * in_f;
    float* yrow = y + b * out_f;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t o = 0; o < out_f; ++o) {
      const int8_t* qrow = weight.q.data() + o * in_f;
      yrow[o] = weight.scales[static_cast<size_t>(o)] * dot_f32_i8(xrow, qrow, in_f);
    }
  }
}

Int4Tensor quantize_int4_grouped(const float* weight, int64_t out_features,
                                 int64_t in_features, int64_t group_size) {
  if (out_features <= 0 || in_features <= 0) {
    throw std::invalid_argument("INT4 quantize: features must be positive");
  }
  if (group_size <= 0) {
    throw std::invalid_argument("group_size must be positive");
  }
  Int4Tensor t;
  t.out_features = out_features;
  t.in_features = in_features;
  t.group_size = group_size;
  t.num_groups = (in_features + group_size - 1) / group_size;
  const int64_t packed_cols = (in_features + 1) / 2;
  t.packed.assign(static_cast<size_t>(out_features * packed_cols), 0);
  t.scales.assign(static_cast<size_t>(out_features * t.num_groups), 0.0f);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < out_features; ++o) {
    const float* row = weight + o * in_features;
    uint8_t* prow = t.packed.data() + o * packed_cols;
    for (int64_t g = 0; g < t.num_groups; ++g) {
      const int64_t begin = g * group_size;
      const int64_t end = std::min(begin + group_size, in_features);
      float amax = 0.0f;
      for (int64_t i = begin; i < end; ++i) {
        amax = std::max(amax, std::fabs(row[i]));
      }
      const float scale = std::max(amax / 7.0f, kEps);
      t.scales[static_cast<size_t>(o * t.num_groups + g)] = scale;
      const float inv = 1.0f / scale;
      for (int64_t i = begin; i < end; ++i) {
        const int qi = clip_int4(static_cast<int>(std::nearbyint(row[i] * inv)));
        const int64_t pidx = i / 2;
        if ((i & 1) == 0) {
          prow[pidx] = pack_nibble_pair(qi, 0);
        } else {
          const int q_even = unpack_nibble(prow[pidx], false);
          prow[pidx] = pack_nibble_pair(q_even, qi);
        }
      }
    }
  }
  return t;
}

void dequantize_int4(const Int4Tensor& tensor, float* out_weight) {
  const int64_t packed_cols = (tensor.in_features + 1) / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < tensor.out_features; ++o) {
    const uint8_t* prow = tensor.packed.data() + o * packed_cols;
    float* wrow = out_weight + o * tensor.in_features;
    for (int64_t i = 0; i < tensor.in_features; ++i) {
      const int64_t g = i / tensor.group_size;
      const float scale =
          tensor.scales[static_cast<size_t>(o * tensor.num_groups + g)];
      const int q = unpack_nibble(prow[i / 2], (i & 1) != 0);
      wrow[i] = static_cast<float>(q) * scale;
    }
  }
}

void gemm_int4(const float* x, const Int4Tensor& weight, float* y,
               int64_t batch) {
  // Unpack once per call into a thread-local scratch row, then FMA.
  // For decode (batch=1) this is dominated by weight traffic; packing still
  // halves the resident weight footprint versus INT8.
  const int64_t out_f = weight.out_features;
  const int64_t in_f = weight.in_features;
  const int64_t packed_cols = (in_f + 1) / 2;

  for (int64_t b = 0; b < batch; ++b) {
    const float* xrow = x + b * in_f;
    float* yrow = y + b * out_f;
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
      std::vector<float> wrow(static_cast<size_t>(in_f));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
      for (int64_t o = 0; o < out_f; ++o) {
        const uint8_t* prow = weight.packed.data() + o * packed_cols;
        for (int64_t i = 0; i < in_f; ++i) {
          const int64_t g = i / weight.group_size;
          const float scale =
              weight.scales[static_cast<size_t>(o * weight.num_groups + g)];
          const int q = unpack_nibble(prow[i / 2], (i & 1) != 0);
          wrow[static_cast<size_t>(i)] = static_cast<float>(q) * scale;
        }
        yrow[o] = dot_f32_f32(xrow, wrow.data(), in_f);
      }
    }
  }
}

void gemm_fp32(const float* x, const float* weight, float* y, int64_t batch,
               int64_t out_features, int64_t in_features) {
  for (int64_t b = 0; b < batch; ++b) {
    const float* xrow = x + b * in_features;
    float* yrow = y + b * out_features;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t o = 0; o < out_features; ++o) {
      yrow[o] = dot_f32_f32(xrow, weight + o * in_features, in_features);
    }
  }
}

}  // namespace kvserve
