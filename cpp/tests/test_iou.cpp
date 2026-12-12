#include <gtest/gtest.h>

#include "skelguard/geometry.hpp"

TEST(Iou, IdenticalPartialAndDegenerate) {
  const float a[] = {0, 0, 2, 2};
  const float b[] = {0, 0, 2, 2, 1, 0, 3, 2, 5, 5, 5, 5};
  float out[3];
  skelguard::iou_matrix(a, 1, b, 3, out);
  EXPECT_NEAR(out[0], 1.0f, 1e-6f);
  EXPECT_NEAR(out[1], 1.0f / 3.0f, 1e-6f);
  EXPECT_EQ(out[2], 0.0f);
}
