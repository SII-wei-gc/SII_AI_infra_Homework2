1. Implement resnet9 with Pytorch (You can use official version in homework 1 or build it yourself). Implement the convolution operator in ResNet9 using CUTLASS and register it as a custom operator in PyTorch. Compare the single-GPU training performance of ResNet9 implemented with PyTorch’s torch.nn and your custom ops.

    1. Maximum the performance by tuning the configuration(template parameter of convolution in CUTLASS). You should try to tune the tile size, number of warps, etc. Report the performance under different configurations.
    2. Explore kernel fusion via specifying the epilogue template parameter in CUTLASS

2. Manually implement mixed-precision training for ResNet9.（amp.autocast in PyTorch is not allowed)

DataSet：MINIST
Device：Single GPU

Following details should be reported:
1. How do you implement the operator using CUTLASS and register it? Find out the optimization techniques of  convolution implementation  in CUTLASS in your homework and report it. Analyse the performance of convolution and entire training process between yours and PyTorch.

2. How do you implement mixed-precision training? Make comparision of Device memory consumption, training  throughput, and final accuracy between PyTorch(both with mixed-precision version in PyTorch and normal version). Profile the Performance using Nsight System.