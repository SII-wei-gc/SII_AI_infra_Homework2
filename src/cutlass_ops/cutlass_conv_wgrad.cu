#include <torch/extension.h>
#include <cuda_runtime.h>

// CUTLASS headers
#include "cutlass/cutlass.h"
#include "cutlass/conv/conv2d_problem_size.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/conv/kernel/default_conv2d_wgrad.h"
#include "cutlass/util/host_tensor.h"

////////////////////////////////////////////////////////////////
// Define CUTLASS Conv2d Wgrad Kernel: fp16 NHWC -> fp16 NHWC
// This computes weight gradients: dw = conv(x, dy)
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

using Conv2dWgradKernel = typename cutlass::conv::kernel::DefaultConv2dWgrad<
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
    cutlass::conv::IteratorAlgorithm::kOptimized
>::Kernel;

using ImplicitGemmWgrad = cutlass::conv::device::ImplicitGemmConvolution<Conv2dWgradKernel>;

////////////////////////////////////////////////////////////////
// PyTorch 接口：计算权重梯度 (Wgrad)
// Input: x [N, H, W, C] - 输入激活
//        dy [N, P, Q, K] - 输出梯度
// Output: dw [K, R, S, C] - 权重梯度
////////////////////////////////////////////////////////////////

torch::Tensor cutlass_conv_wgrad(
    torch::Tensor x,        // [N,H,W,C] - 输入激活
    torch::Tensor dy,       // [N,P,Q,K] - 输出梯度
    int64_t pad_h, int64_t pad_w,
    int64_t stride_h, int64_t stride_w,
    int64_t R, int64_t S    // 卷积核大小
) {
    TORCH_CHECK(x.is_cuda(), "x must be cuda");
    TORCH_CHECK(dy.is_cuda(), "dy must be cuda");

    int N = x.size(0);
    int H = x.size(1);
    int W = x.size(2);
    int C = x.size(3);

    int P = dy.size(1);
    int Q = dy.size(2);
    int K = dy.size(3);

    // 输出权重梯度形状: [K, R, S, C]
    auto options = x.options();
    torch::Tensor dw = torch::empty({K, static_cast<int>(R), static_cast<int>(S), C}, options);

    // mode (kCrossCorrelation or kConvolution)
    cutlass::conv::Mode mode = cutlass::conv::Mode::kCrossCorrelation;

    // Split K dimension into 1 partitions
    int split_k_slices = 1;

    // Construct Conv2dProblemSize
    // For Wgrad: 
    // - activation (x): [N, H, W, C]
    // - gradient (dy): [N, P, Q, K] 
    // - weight gradient (dw): [K, R, S, C]
    cutlass::conv::Conv2dProblemSize problem_size(
        cutlass::Tensor4DCoord(N, H, W, C),  // activation
        cutlass::Tensor4DCoord(K, static_cast<int>(R), static_cast<int>(S), C),  // weight gradient output
        cutlass::Tensor4DCoord(static_cast<int>(pad_h), static_cast<int>(pad_h), static_cast<int>(pad_w), static_cast<int>(pad_w)),
        cutlass::MatrixCoord(static_cast<int>(stride_h), static_cast<int>(stride_w)),
        cutlass::MatrixCoord(1, 1),  // dilation
        cutlass::Tensor4DCoord(N, P, Q, K),  // gradient (dy)
        mode,
        split_k_slices
    );

    // Create tensor references using packed layout
    // For Wgrad: A = activation (x), B = gradient (dy), C = weight gradient (dw)
    // 布局：A 对应 Output (dy: [N, P, Q, K])，B 对应 Activation (x: [N, H, W, C])
    LayoutInputA layout_a = LayoutInputA::packed(
        cutlass::Tensor4DCoord(N, P, Q, K)  // dy
    );
    LayoutInputB layout_b = LayoutInputB::packed(
        cutlass::Tensor4DCoord(N, H, W, C)  // x
    );

    LayoutOutput layout_c = LayoutOutput::packed(cutlass::Tensor4DCoord(K, static_cast<int>(R), static_cast<int>(S), C));

    
    // A <- dy  [Output]
    cutlass::TensorRef<ElementInputA, LayoutInputA> tensor_a_ref(
        reinterpret_cast<ElementInputA*>(dy.data_ptr<at::Half>()),
        layout_a
    );

    // B <- x   [Activation]
    cutlass::TensorRef<ElementInputB, LayoutInputB> tensor_b_ref(
        reinterpret_cast<ElementInputB*>(x.data_ptr<at::Half>()),
        layout_b
    );

    // C/D 仍然是 dw
    cutlass::TensorRef<ElementOutput, LayoutOutput> tensor_c_ref(
        reinterpret_cast<ElementOutput*>(dw.data_ptr<at::Half>()),
        LayoutOutput::packed(cutlass::Tensor4DCoord(K, static_cast<int>(R), static_cast<int>(S), C))
    );


    // Construct ImplicitGemm::Arguments structure
    typename ImplicitGemmWgrad::Arguments arguments{
        problem_size,
        tensor_a_ref,
        tensor_b_ref,
        tensor_c_ref,
        tensor_c_ref,
        {ElementComputeEpilogue(1.0f), ElementComputeEpilogue(0.0f)},  // alpha, beta
    };

    // Initialize CUTLASS Convolution
    ImplicitGemmWgrad implicit_gemm_op;

    size_t workspace_size = implicit_gemm_op.get_workspace_size(arguments);
    cutlass::device_memory::allocation<uint8_t> workspace(workspace_size);

    cutlass::Status status = implicit_gemm_op.can_implement(arguments);
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Wgrad can_implement failed");

    status = implicit_gemm_op.initialize(arguments, workspace.get());
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Wgrad initialize failed");

    // Launch initialized CUTLASS kernel
    status = implicit_gemm_op();
    TORCH_CHECK(status == cutlass::Status::kSuccess, "CUTLASS Wgrad run failed");

    return dw;
}

