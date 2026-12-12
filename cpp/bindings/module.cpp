#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "skelguard/geometry.hpp"

namespace nb = nanobind;
using Boxes = nb::ndarray<const float, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu>;

NB_MODULE(_core, m) {
  m.def("iou_matrix", [](Boxes a, Boxes b) {
    const size_t n = a.shape(0), k = b.shape(0);
    float* out = new float[n * k];
    nb::capsule owner(out, [](void* p) noexcept { delete[] static_cast<float*>(p); });
    skelguard::iou_matrix(a.data(), n, b.data(), k, out);
    return nb::ndarray<nb::numpy, float, nb::ndim<2>>(out, {n, k}, owner);
  });
}
