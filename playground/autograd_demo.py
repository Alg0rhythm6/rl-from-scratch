# Author: Alg0rhythm6
# Date: 2026-11-25 16:52:55
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/playground/autograd_demo.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

"""Compute partial derivatives with torch.autograd.grad."""

import torch

x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
f = x * 2 + y
print(torch.autograd.grad(f, (x, y)))       # df/dx = 2, df/dy = 1
