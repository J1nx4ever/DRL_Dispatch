import torch
print("PyTorch版本:", torch.__version__)
print("CUDA是否可用:", torch.cuda.is_available())
print("编译时CUDA版本:", torch.version.cuda)
print("当前PyTorch支持的GPU架构:", torch.cuda.get_arch_list())