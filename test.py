import torch

print("GPU:", torch.cuda.get_device_name(0))

x = torch.randn(1000, 1000).cuda()
y = x @ x

print("Device:", y.device)
print("Test passed!")