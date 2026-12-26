#pragma once

#include <cstdint>
#include <vector>

namespace kvserve {

// Symmetric per-output-channel (per-row) INT8 quantization of a row-major
// weight matrix W[out_features, in_features]:
//
//   scale[o] = max( max_i |W[o, i]| / 127, eps )
//   Q[o, i]  = clip( round(W[o, i] / scale[o]), -127, 127 )
//   W_hat    = Q * scale
//
// Zero is represented exactly. The reconstruction error on each row is
// bounded by scale[o] / 2.
struct Int8Tensor {
  int64_t out_features = 0;
  int64_t in_features = 0;
  std::vector<int8_t> q;       // [out, in]
  std::vector<float> scales;   // [out]
};

Int8Tensor quantize_int8_per_channel(const float* weight, int64_t out_features,
                                     int64_t in_features);

void dequantize_int8(const Int8Tensor& tensor, float* out_weight);

// Y[batch, out] = X[batch, in] @ dequant(W)^T
// Computed as scale[o] * sum_i X[b, i] * Q[o, i], with AVX2 FMA when available
// and OpenMP over output channels.
void gemm_int8(const float* x, const Int8Tensor& weight, float* y,
               int64_t batch);

// Group-wise symmetric INT4 quantization. Each group of `group_size`
// consecutive input features of a row shares one FP32 scale:
//
//   scale[o, g] = max( max |W| / 7, eps )
//   q in [-7, 7]
//
// Two signed INT4 values are packed into one byte (low nibble = even index).
struct Int4Tensor {
  int64_t out_features = 0;
  int64_t in_features = 0;
  int64_t group_size = 0;
  int64_t num_groups = 0;          // ceil(in_features / group_size)
  std::vector<uint8_t> packed;     // [out, ceil(in/2)]
  std::vector<float> scales;       // [out, num_groups]
};

Int4Tensor quantize_int4_grouped(const float* weight, int64_t out_features,
                                 int64_t in_features, int64_t group_size);

void dequantize_int4(const Int4Tensor& tensor, float* out_weight);

void gemm_int4(const float* x, const Int4Tensor& weight, float* y,
               int64_t batch);

// Reference FP32 GEMM: Y = X @ W^T. Used as the numerical baseline.
void gemm_fp32(const float* x, const float* weight, float* y, int64_t batch,
               int64_t out_features, int64_t in_features);

}  // namespace kvserve
