import torch

x = torch.tensor([2.0, 3.0], requires_grad=True)
y = x * 2  # y 是一个非叶子张量，其 requires_grad 自动为 True

y.retain_grad()  # 关键：告诉 PyTorch 别删掉 y 的梯度

z = y.sum()
z.backward()

print(x.grad)  # 可以正常获取叶子张量 x 的梯度 (tensor([2., 2.]))
print(y.grad)  # 因为调用了 retain_grad()，这里也可以正常获取 y 的梯度 (tensor([1., 1.]))