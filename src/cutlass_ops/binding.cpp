#include <torch/extension.h>

torch::Tensor cutlass_conv_fprop(
    torch::Tensor x,
    torch::Tensor w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w
);

torch::Tensor cutlass_conv_wgrad(
    torch::Tensor x,
    torch::Tensor dy,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t R,
    int64_t S
);

torch::Tensor cutlass_conv_dgrad(
    torch::Tensor dy,
    torch::Tensor w,
    int64_t pad_h,
    int64_t pad_w,
    int64_t stride_h,
    int64_t stride_w,
    int64_t H,
    int64_t W
);

TORCH_LIBRARY(my_ops, m) {
    m.def("cutlass_conv_fprop(Tensor x, Tensor w, int pad_h, int pad_w, int stride_h, int stride_w) -> Tensor");
    m.def("cutlass_conv_wgrad(Tensor x, Tensor dy, int pad_h, int pad_w, int stride_h, int stride_w, int R, int S) -> Tensor");
    m.def("cutlass_conv_dgrad(Tensor dy, Tensor w, int pad_h, int pad_w, int stride_h, int stride_w, int H, int W) -> Tensor");
}

TORCH_LIBRARY_IMPL(my_ops, CUDA, m) {
    m.impl("cutlass_conv_fprop", cutlass_conv_fprop);
    m.impl("cutlass_conv_wgrad", cutlass_conv_wgrad);
    m.impl("cutlass_conv_dgrad", cutlass_conv_dgrad);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "CUTLASS convolution extension";
}
