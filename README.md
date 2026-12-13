# `gsplat-cpu-c99`

Zero-dependency ISO C99 **Differentiable 2D/3D Gaussian Splatting Renderer & Analytical Adam Optimizer** written from scratch (`-std=c99 -Wall -Wextra -Werror -lm`).

## Architecture

1. **3D→2D EWA Gaussian Splatting Forward Pipeline (`src/gs_math.c`, `src/gs_render3d.c`)**
   - 3D anisotropic Gaussian primitives: position $\mu \in \mathbb{R}^3$, scale $s \in \mathbb{R}_+^3$, quaternion rotation $q$, opacity $\alpha$, RGB color $c$.
   - Full 3D covariance $\Sigma = R S S^T R^T$ projected via the perspective EWA Jacobian $J$ to screen-space covariance $\Sigma' = J W \Sigma W^T J^T + 0.3 I$.
   - Front-to-back depth sorting and $\alpha$-compositing ($C = \sum_i c_i w_i T_i + T_N C_{\text{bg}}$) with $T < 10^{-4}$ early ray termination.
   - Procedural 2,400-Gaussian 3D scene (iridescent (2,3) torus knot + 3-arm logarithmic spiral galaxy + volumetric core) rendered across multi-view turntable cameras at `320×240`.

2. **Exact Analytical Differentiable Backward Pass & Adam Optimizer (`src/gs_diff2d.c`)**
   - Exact back-to-front transmittance recursion computing $\partial L / \partial \mu$, $\partial L / \partial \Sigma^{-1}$, $\partial L / \partial c$, and $\partial L / \partial \alpha$ verified against **central finite differences (`< 1e-5` relative error)**.
   - Exact chain-rule mapping to unconstrained parameters $(\mu_x, \mu_y, \log s_x, \log s_y, \theta, \text{logit }\alpha, \text{logit }c)$ so $\Sigma^{-1}$ stays strictly positive-definite during optimization.
   - Built-in Adam optimizer with cosine LR decay and **adaptive Gaussian splitting/cloning densification**.

## Quick Start

```bash
# Build release binary (0 warnings)
make all

# Run release unit tests (5 suites including finite-difference gradcheck)
make test

# Run ASan + UBSan test suite (0 leaks, 0 UB)
make test-san

# Run gradcheck + 2D image fitting + 3D turntable render + 300-DPI gallery
make run
```
