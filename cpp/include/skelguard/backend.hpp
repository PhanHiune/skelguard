#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace skelguard {

struct Tensor {
  std::vector<std::int64_t> shape;
  std::vector<float> data;
};

// Giao diện công khai không phụ thuộc runtime cụ thể. Cài đặt ở cpp/src/backend/ (giai đoạn 3).
class IInferenceBackend {
 public:
  virtual ~IInferenceBackend() = default;
  virtual void load(const std::string& model_path, const std::string& device) = 0;
  virtual std::vector<Tensor> infer(const Tensor& input) = 0;
};

}  // namespace skelguard
