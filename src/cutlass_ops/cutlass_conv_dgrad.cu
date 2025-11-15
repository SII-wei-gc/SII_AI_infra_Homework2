#include <torch/extension.h>
#include <cuda_runtime.h>

// CUTLASS headers
#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/threadblock/threadblock_swizzle.h"
#include "cutlass/util/host_tensor.h"

////////////////////////////////////////////////////////////////
// Define CUTLASS Conv2d Dgrad Kernel: fp16 NHWC -> fp16 NHWC
// This computes input gradients: dx = conv_transpose(dy, w)
// Supports arbitrary stride values (kStrided)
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

using SwizzleThreadBlock = cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<>;

constexpr int NumStages = 2;

using EpilogueOp = cutlass::epilogue::thread::LinearCombination<
    ElementOutput,
    128 / cutlass::sizeof_bits<ElementOutput>::value,  // Elements per vector access (128 bits / 16 bits = 8 for fp16)
    ElementAccumulator,
    ElementComputeEpilogue
>;

using Conv2dDgradKernel = typename cutlass::conv::kernel::DefaultConv2dDgrad<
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
    cutlass::arch::OpMultiplyAdd,
    cutlass::conv::IteratorAlgorithm::kOptimized,
    cutlass::conv::StrideSupport::kStrided  // Support arbitrary stride values
>::Kernel;

using ImplicitGemmDgrad = cutlass::conv::device::ImplicitGemmConvolution<Conv2dDgradKernel>;

////////////////////////////////////////////////////////////////
// PyTorch 接口：计算输入梯度 (Dgrad)
// Input: dy [N, P, Q, K] - 输出梯度
//        w [K, R, S, C] - 权重
// Output: dx [N, H, W, C] - 输入梯度
// Note: Supports arbitrary stride values (kStrided)
////////////////////////////////////////////////////////////////

torch::Tensor cutlass_conv_dgrad(
    torch::Tensor dy,       // [N,P,Q,K] - 输出梯度
    torch::Tensor w,         // [K,R,S,C] - 权重
    int64_t pad_h, int64_t pad_w,
    int64_t stride_h, int64_t stride_w,
    int64_t H, int64_t W    // 输入特征图大小
) {
    TORCH_CHECK(dy.is_cuda(), "dy must be cuda");
    TORCH_CHECK(w.is_cuda(), "w must be cuda");

    int N = dy.size(0);
    int P = dy.size(1);
    int Q = dy.size(2);
    int K = dy.size(3);

    int R = w.size(1);
    int S = w.size(2);
    int C = w.size(3);

    // 输出输入梯度形状: [N, H, W, C]
    auto options = dy.options();
    torch::Tensor dx = torch::empty({N, static_cast<int>(H), static_cast<int>(W), C}, options);

    // mode (kCrossCorrelation or kConvolution)
    cutlass::conv::Mode mode = cutlass::conv::Mode::kCrossCorrelation;

    // Split K dimension into 1 partitions
    int split_k_slices = 1;

    // Construct Conv2dProblemSize
    // For Dgrad: 
    // - gradient (dy): [N, P, Q, K]
    // - weight (w): [K, R, S, C]
    // - input gradient (dx): [N, H, W, C]
    cutlass::conv::Conv2dProblemSize problem_size(
        cutlass::Tensor4DCoord(N, static_cast<int>(H), static_cast<int>(W), C),  // input gradient output
        cutlass::Tensor4DCoord(K, static_cast<int>(R), static_cast<int>(S), C),  // weight
        cutlass::Tensor4DCoord(static_cast<int>(pad_h), static_cast<int>(pad_h), static_cast<int>(pad_w), static_cast<int>(pad_w)),
        cutlass::MatrixCoord(static_cast<int>(stride_h), static_cast<int>(stride_w)),
        cutlass::MatrixCoord(1, 1),  // dilation
        cutlass::Tensor4DCoord(N, P, Q, K),  // gradient (dy)
        mode,
        split_k_slices
    );

    // Create tensor references using packed layout
    // For Dgrad: A = gradient (dy), B = weight (w), C = input gradient (dx)
    LayoutInputA layout_a = LayoutInputA::packed(cutlass::Tensor4DCoord(N, P, Q, K));
    LayoutInputB layout_b = LayoutInputB::packed(cutlass::Tensor4DCoord(K, static_cast<int>(R), static_cast<int>(S), C));
    LayoutOutput layout_c = LayoutOutput::packed(cutlass::Tensor4DCoord(N, static_cast<int>(H), static_cast<int>(W), C));

    cutlass::TensorRef<ElementInputA, LayoutInputA> tensor_a_ref(
        reinterpret_cast<ElementInputA*>(dy.data_ptr<at::Half>()),
        layout_a
    );

    cutlass::TensorRef<ElementInputB, LayoutInputB> tensor_b_ref(
        reinterpret_cast<ElementInputB*>(w.data_ptr<at::Half>()),
        layout_b
    );

    cutlass::TensorRef<ElementOutput, LayoutOutput> tensor_c_ref(
        reinterpret_cast<ElementOutput*>(dx.data_ptr<at::Half>()),
        layout_c
    );

    // Construct ImplicitGemm::Arguments structure
    typename ImplicitGemmDgrad::Arguments arguments{
        problem_size,
        tensor_a_ref,
        tensor_b_ref,
        tensor_c_ref,
        tensor_c_ref,
        {ElementComputeEpilogue(1.0f), ElementComputeEpilogue(0.0f)},  // alpha, beta
    };

    // Initialize CUTLASS Convolution
    ImplicitGemmDgrad implicit_gemm_op;

    size_t workspace_size = implicit_gemm_op.get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

    cutlass::Status status = implicit_gemm_op.can_implement(arguments);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Dgrad can_implement failed");

    status = implicit_gemm_op.initialize(arguments, workspace.get());
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Dgrad initialize failed");

    // Launch initialized CUTLASS kernel
    status = implicit_gemm_op();
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Dgrad run failed");

    return dx;
}

