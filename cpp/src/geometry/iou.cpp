#include "skelguard/geometry.hpp"

#include <algorithm>

namespace skelguard {

void iou_matrix(const float* a, std::size_t n, const float* b, std::size_t m, float* out) {
  for (std::size_t i = 0; i < n; ++i) {
    const float* p = a + 4 * i;
    const float area_p = std::max(0.f, p[2] - p[0]) * std::max(0.f, p[3] - p[1]);
    for (std::size_t j = 0; j < m; ++j) {
      const float* q = b + 4 * j;
      const float area_q = std::max(0.f, q[2] - q[0]) * std::max(0.f, q[3] - q[1]);
      const float w = std::max(0.f, std::min(p[2], q[2]) - std::max(p[0], q[0]));
      const float h = std::max(0.f, std::min(p[3], q[3]) - std::max(p[1], q[1]));
      const float inter = w * h;
      const float uni = area_p + area_q - inter;
      out[i * m + j] = uni > 0.f ? inter / uni : 0.f;
    }
  }
}

}  // namespace skelguard
