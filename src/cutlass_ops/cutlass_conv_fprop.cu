#include <torch/extension.h>
#include <cuda_runtime.h>

// CUTLASS headers
#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/util/host_tensor.h"

////////////////////////////////////////////////////////////////
// Define CUTLASS Conv2d Fprop Kernel: fp16 NHWC -> fp16 NHWC
////////////////////////////////////////////////////////////////

using ElementInputA      = cutlass::half_t;
using ElementInputB      = cutlass::half_t;
using ElementOutput      = cutlass::half_t;
using ElementAccumulator = float;
using ElementComputeEpilogue = float;

using LayoutInputA = cutlass::layout::TensorNHWC;
using LayoutInputB = cutlass::layout::TensorNHWC;
using LayoutOutput = cutlass::layout::TensorNHWC;

using MMAOp = cutlass::arch::OpClassTensorOp;
using SmArch = cutlass::arch::Sm90;   // Hopper architecture

using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;  // For fp16 on Sm90

using SwizzleThreadBlock = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

constexpr int NumStages = 2;

using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,  // Elements per vector access (128 bits / 16 bits = 8 for fp16)
    ElementAccumulator,
    ElementComputeEpilogue
>;

using Conv2dFpropKernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
    ElementInputA, LayoutInputA,
    ElementInputB, LayoutInputB,
    ElementOutput, LayoutOutput,
    ElementAccumulator,
    MMAOp,
    SmArch,
    ThreadblockShape,
    WarpShape,
    InstructionShape,
    EpilogueOp,
    SwizzleThreadBlock,
    NumStages,
    cutlass::arch::OpMultiplyAdd
>::Kernel;

using ImplicitGemm = cutlass::conv::device::ImplicitGemmConvolution<Conv2dFpropKernel>;

////////////////////////////////////////////////////////////////
// PyTorch 接口：只做 Fprop
////////////////////////////////////////////////////////////////

torch::Tensor cutlass_conv_fprop(
    torch::Tensor x,        // [N,H,W,C]
    torch::Tensor w,        // [K,R,S,C]
    int64_t pad_h, int64_t pad_w,
    int64_t stride_h, int64_t stride_w
) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda");
    TORCH_CHECK(w.is_cuda(), "w must be cuda");

    int N = x.size(0);
    int H = x.size(1);
    int W = x.size(2);
    int C = x.size(3);

    int K = w.size(0);
    int R = w.size(1);
    int S = w.size(2);

    int P = (H + 2*static_cast<int>(pad_h) - R) / static_cast<int>(stride_h) + 1;
    int Q = (W + 2*static_cast<int>(pad_w) - S) / static_cast<int>(stride_w) + 1;

    auto options = x.options();
    torch::Tensor y = torch::empty({N, P, Q, K}, options);

    // mode (kCrossCorrelation or kConvolution)
    cutlass::conv::Mode mode = cutlass::conv::Mode::kCrossCorrelation;

    // Split K dimension into 1 partitions
    int split_k_slices = 1;

    // Construct Conv2dProblemSize
    cutlass::conv::Conv2dProblemSize problem_size(
        cutlass::Tensor4DCoord(N, H, W, C),
        cutlass::Tensor4DCoord(K, R, S, C),
        cutlass::Tensor4DCoord(static_cast<int>(pad_h), static_cast<int>(pad_h), static_cast<int>(pad_w), static_cast<int>(pad_w)),
        cutlass::MatrixCoord(static_cast<int>(stride_h), static_cast<int>(stride_w)),
        cutlass::MatrixCoord(1, 1),  // dilation
        cutlass::Tensor4DCoord(N, P, Q, K),
        mode,
        split_k_slices
    );

    // Create tensor references using packed layout
    LayoutInputA layout_a = LayoutInputA::packed(cutlass::Tensor4DCoord(N, H, W, C));
    LayoutInputB layout_b = LayoutInputB::packed(cutlass::Tensor4DCoord(K, R, S, C));
    LayoutOutput layout_c = LayoutOutput::packed(cutlass::Tensor4DCoord(N, P, Q, K));

    // Use at::Half (PyTorch's half type) to get data pointer, then cast to cutlass::half_t
    cutlass::TensorRef<ElementInputA, LayoutInputA> tensor_a_ref(
        reinterpret_cast<ElementInputA*>(x.data_ptr<at::Half>()),
        layout_a
    );

    cutlass::TensorRef<ElementInputB, LayoutInputB> tensor_b_ref(
        reinterpret_cast<ElementInputB*>(w.data_ptr<at::Half>()),
        layout_b
    );

    cutlass::TensorRef<ElementOutput, LayoutOutput> tensor_c_ref(
        reinterpret_cast<ElementOutput*>(y.data_ptr<at::Half>()),
        layout_c
    );

    // Construct ImplicitGemm::Arguments structure
    typename ImplicitGemm::Arguments arguments{
        problem_size,
        tensor_a_ref,
        tensor_b_ref,
        tensor_c_ref,
        tensor_c_ref,
        {ElementComputeEpilogue(1.0f), ElementComputeEpilogue(0.0f)},  // alpha, beta
    };

    // Initialize CUTLASS Convolution
    ImplicitGemm implicit_gemm_op;

    size_t workspace_size = implicit_gemm_op.get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

    cutlass::Status status = implicit_gemm_op.can_implement(arguments);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS can_implement failed");

    status = implicit_gemm_op.initialize(arguments, workspace.get());
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS initialize failed");

    // Launch initialized CUTLASS kernel
    status = implicit_gemm_op();
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS run failed");

    return y;
}
