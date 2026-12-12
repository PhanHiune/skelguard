#pragma once
#include <cstddef>

namespace skelguard {

// a: [n,4], b: [m,4] dạng x1,y1,x2,y2 liên tục theo hàng; out: [n,m].
// Box suy biến (diện tích <= 0) cho IoU = 0.
void iou_matrix(const float* a, std::size_t n, const float* b, std::size_t m, float* out);

}  // namespace skelguard
