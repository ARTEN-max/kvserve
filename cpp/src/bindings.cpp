#include <cstring>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "kvserve/block_manager.hpp"
#include "kvserve/quant.hpp"

namespace py = pybind11;

namespace {

py::array_t<float> require_f32_2d(const py::array& arr, const char* name) {
  if (arr.ndim() != 2) {
    throw std::invalid_argument(std::string(name) + " must be 2-D");
  }
  py::array_t<float, py::array::c_style | py::array::forcecast> cast(arr);
  return cast;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "kvserve C++ kernels: paged KV block manager and weight quantization";

  py::register_exception<kvserve::BlockExhaustedError>(m, "BlockExhaustedError");

  py::class_<kvserve::BlockManager::Stats>(m, "BlockStats")
      .def_readonly("num_blocks", &kvserve::BlockManager::Stats::num_blocks)
      .def_readonly("block_size", &kvserve::BlockManager::Stats::block_size)
      .def_readonly("free_blocks", &kvserve::BlockManager::Stats::free_blocks)
      .def_readonly("allocated_blocks",
                    &kvserve::BlockManager::Stats::allocated_blocks)
      .def_readonly("num_sequences", &kvserve::BlockManager::Stats::num_sequences)
      .def_readonly("used_slots", &kvserve::BlockManager::Stats::used_slots)
      .def_readonly("allocated_slots",
                    &kvserve::BlockManager::Stats::allocated_slots)
      .def_readonly("utilization", &kvserve::BlockManager::Stats::utilization)
      .def_readonly("pool_occupancy",
                    &kvserve::BlockManager::Stats::pool_occupancy)
      .def_readonly("internal_fragmentation",
                    &kvserve::BlockManager::Stats::internal_fragmentation)
      .def("__repr__", [](const kvserve::BlockManager::Stats& s) {
        return "<BlockStats free=" + std::to_string(s.free_blocks) +
               " alloc=" + std::to_string(s.allocated_blocks) +
               " util=" + std::to_string(s.utilization) + ">";
      });

  py::class_<kvserve::BlockManager>(m, "BlockManager")
      .def(py::init<int64_t, int64_t>(), py::arg("num_blocks"),
           py::arg("block_size"))
      .def_property_readonly("num_blocks", &kvserve::BlockManager::num_blocks)
      .def_property_readonly("block_size", &kvserve::BlockManager::block_size)
      .def("num_free_blocks", &kvserve::BlockManager::num_free_blocks)
      .def("num_sequences", &kvserve::BlockManager::num_sequences)
      .def("has_sequence", &kvserve::BlockManager::has_sequence)
      .def("seq_len", &kvserve::BlockManager::seq_len)
      .def("block_table", &kvserve::BlockManager::block_table)
      .def("blocks_needed", &kvserve::BlockManager::blocks_needed)
      .def("can_allocate", &kvserve::BlockManager::can_allocate)
      .def("can_grow", &kvserve::BlockManager::can_grow)
      .def("allocate_sequence", &kvserve::BlockManager::allocate_sequence)
      .def("append_tokens", &kvserve::BlockManager::append_tokens)
      .def("free_sequence", &kvserve::BlockManager::free_sequence)
      .def("preempt", &kvserve::BlockManager::preempt)
      .def("stats", &kvserve::BlockManager::stats)
      .def("check_invariants", &kvserve::BlockManager::check_invariants)
      .def("locate", &kvserve::BlockManager::locate);

  py::class_<kvserve::Int8Tensor>(m, "Int8Tensor")
      .def_readonly("out_features", &kvserve::Int8Tensor::out_features)
      .def_readonly("in_features", &kvserve::Int8Tensor::in_features)
      .def_property_readonly("q",
                             [](const kvserve::Int8Tensor& t) {
                               py::array_t<int8_t> arr(
                                   {t.out_features, t.in_features});
                               std::memcpy(arr.mutable_data(), t.q.data(),
                                           t.q.size() * sizeof(int8_t));
                               return arr;
                             })
      .def_property_readonly("scales", [](const kvserve::Int8Tensor& t) {
        py::array_t<float> arr(t.out_features);
        std::memcpy(arr.mutable_data(), t.scales.data(),
                    t.scales.size() * sizeof(float));
        return arr;
      });

  py::class_<kvserve::Int4Tensor>(m, "Int4Tensor")
      .def_readonly("out_features", &kvserve::Int4Tensor::out_features)
      .def_readonly("in_features", &kvserve::Int4Tensor::in_features)
      .def_readonly("group_size", &kvserve::Int4Tensor::group_size)
      .def_readonly("num_groups", &kvserve::Int4Tensor::num_groups)
      .def_property_readonly("packed",
                             [](const kvserve::Int4Tensor& t) {
                               const int64_t cols = (t.in_features + 1) / 2;
                               py::array_t<uint8_t> arr({t.out_features, cols});
                               std::memcpy(arr.mutable_data(), t.packed.data(),
                                           t.packed.size() * sizeof(uint8_t));
                               return arr;
                             })
      .def_property_readonly("scales", [](const kvserve::Int4Tensor& t) {
        py::array_t<float> arr({t.out_features, t.num_groups});
        std::memcpy(arr.mutable_data(), t.scales.data(),
                    t.scales.size() * sizeof(float));
        return arr;
      });

  m.def(
      "quantize_int8_per_channel",
      [](const py::array& weight) {
        auto w = require_f32_2d(weight, "weight");
        const int64_t out_f = w.shape(0);
        const int64_t in_f = w.shape(1);
        kvserve::Int8Tensor result;
        {
          py::gil_scoped_release release;
          result = kvserve::quantize_int8_per_channel(w.data(), out_f, in_f);
        }
        return result;
      },
      py::arg("weight"));

  m.def(
      "dequantize_int8",
      [](const kvserve::Int8Tensor& t) {
        py::array_t<float> out({t.out_features, t.in_features});
        {
          py::gil_scoped_release release;
          kvserve::dequantize_int8(t, out.mutable_data());
        }
        return out;
      },
      py::arg("tensor"));

  m.def(
      "gemm_int8",
      [](const py::array& x, const kvserve::Int8Tensor& weight) {
        auto xc = require_f32_2d(x, "x");
        if (xc.shape(1) != weight.in_features) {
          throw std::invalid_argument("gemm_int8: inner dimension mismatch");
        }
        py::array_t<float> y({xc.shape(0), weight.out_features});
        {
          py::gil_scoped_release release;
          kvserve::gemm_int8(xc.data(), weight, y.mutable_data(), xc.shape(0));
        }
        return y;
      },
      py::arg("x"), py::arg("weight"));

  m.def(
      "quantize_int4_grouped",
      [](const py::array& weight, int64_t group_size) {
        auto w = require_f32_2d(weight, "weight");
        kvserve::Int4Tensor result;
        {
          py::gil_scoped_release release;
          result = kvserve::quantize_int4_grouped(w.data(), w.shape(0),
                                                  w.shape(1), group_size);
        }
        return result;
      },
      py::arg("weight"), py::arg("group_size") = 32);

  m.def(
      "dequantize_int4",
      [](const kvserve::Int4Tensor& t) {
        py::array_t<float> out({t.out_features, t.in_features});
        {
          py::gil_scoped_release release;
          kvserve::dequantize_int4(t, out.mutable_data());
        }
        return out;
      },
      py::arg("tensor"));

  m.def(
      "gemm_int4",
      [](const py::array& x, const kvserve::Int4Tensor& weight) {
        auto xc = require_f32_2d(x, "x");
        if (xc.shape(1) != weight.in_features) {
          throw std::invalid_argument("gemm_int4: inner dimension mismatch");
        }
        py::array_t<float> y({xc.shape(0), weight.out_features});
        {
          py::gil_scoped_release release;
          kvserve::gemm_int4(xc.data(), weight, y.mutable_data(), xc.shape(0));
        }
        return y;
      },
      py::arg("x"), py::arg("weight"));

  m.def(
      "gemm_fp32",
      [](const py::array& x, const py::array& weight) {
        auto xc = require_f32_2d(x, "x");
        auto wc = require_f32_2d(weight, "weight");
        if (xc.shape(1) != wc.shape(1)) {
          throw std::invalid_argument("gemm_fp32: inner dimension mismatch");
        }
        py::array_t<float> y({xc.shape(0), wc.shape(0)});
        {
          py::gil_scoped_release release;
          kvserve::gemm_fp32(xc.data(), wc.data(), y.mutable_data(), xc.shape(0),
                             wc.shape(0), wc.shape(1));
        }
        return y;
      },
      py::arg("x"), py::arg("weight"));

  m.def("cpu_supports_avx2", []() {
#if defined(__AVX2__)
    return true;
#else
    return false;
#endif
  });

#ifdef _OPENMP
  m.def("openmp_max_threads", []() { return omp_get_max_threads(); });
#else
  m.def("openmp_max_threads", []() { return 1; });
#endif
}
