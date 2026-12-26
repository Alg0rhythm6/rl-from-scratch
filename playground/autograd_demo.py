"""Compute partial derivatives with torch.autograd.grad."""

import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
f = x * 2 + y
print(torch.autograd.grad(f, (x, y)))       # df/dx = 2, df/dy = 1
