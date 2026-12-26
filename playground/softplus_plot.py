# Author: Alg0rhythm6
# Date: 2026-12-25 20:04:32
# LastEditors: Alg0rhythm6
# LastEditTime: 2026-12-26 00:24:24
# FilePath: /rl-from-scratch/playground/softplus_plot.py
#
# Copyright (c) 2026 by Alg0rhythm6. Released under the MIT License.

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


def main() -> None:
    x = torch.linspace(-8, 8, 400)
    softplus_y = F.softplus(x)
    relu_y = torch.relu(x)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x.numpy(), softplus_y.numpy(), label=r"$\mathrm{softplus}(x)=\log(1+e^x)$")
    ax.plot(x.numpy(), relu_y.numpy(), "--", label="ReLU")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Softplus and ReLU")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    output_path = Path(__file__).with_name("softplus_plot.png")
    fig.savefig(output_path, dpi=160)
    print(f"Plot saved to {output_path}")


if __name__ == "__main__":
    main()
