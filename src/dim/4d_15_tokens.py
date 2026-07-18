import torch
import matplotlib.pyplot as plt

"""
grad changes every step because it depends on current errors (y - y_hat)
As weights improve → errors shrink → gradients shrink → loss shrinks.
============================================================
LAW / DOCS SECTION (4D, book-ready)
============================================================
Model (4D, no bias):
  y_hat_i = W1*x1 + W2*x2 + W3*x3 + W4*x4
  Vector form: y_hat = X @ W

Error (per sample):
  e_i = y_i - y_hat_i

Loss (MSE):
  Loss = (1/N) * Σ (e_i^2)

Gradient (vector of partial derivatives):
  grad = d(Loss)/dW = [dLoss/dW1, dLoss/dW2, dLoss/dW3, dLoss/dW4]

Update (Gradient Descent):
  ΔW = -lr * grad
  W_new = W_old + ΔW   (same as W_old - lr*grad)

Important notes:
  - grad changes every step because errors change when W changes.
  - when Loss goes down, usually |grad| also goes down.
============================================================

-------------------------
4D DATA (X -> y)   [15 samples]
True rule used: y = 2*x1 + 4*x2 + 6*x3 + 8*x4
-------------------------
"""

X = torch.tensor([ # 15 sample TOKENS
    [1.0, 0.0, 0.0, 0.0],   # -> 2
    [0.0, 1.0, 0.0, 0.0],   # -> 4
    [0.0, 0.0, 1.0, 0.0],   # -> 6
    [0.0, 0.0, 0.0, 1.0],   # -> 8
    [1.0, 2.0, 3.0, 4.0],   # -> 60
    [2.0, 0.0, 1.0, 3.0],   # -> 34
    [1.0, 1.0, 1.0, 1.0],   # -> 20
    [2.0, 2.0, 2.0, 2.0],   # -> 40
    [3.0, 1.0, 0.0, 2.0],   # -> 26
    [0.0, 3.0, 2.0, 1.0],   # -> 32
    [4.0, 0.0, 0.0, 1.0],   # -> 16
    [0.0, 2.0, 4.0, 1.0],   # -> 40
    [5.0, 1.0, 2.0, 0.0],   # -> 26
    [1.0, 4.0, 0.0, 2.0],   # -> 34
    [2.0, 3.0, 1.0, 5.0],   # -> 62
], dtype=torch.float32)

y = torch.tensor([ # Predictions
    2.0,
    4.0,
    6.0,
    8.0,
    60.0,
    34.0,
    20.0,
    40.0,
    26.0,
    32.0,
    16.0,
    40.0,
    26.0,
    34.0,
    62.0,
], dtype=torch.float32)

print("DATA (X -> y):")
for xi, yi in zip(X.tolist(), y.tolist()):
    print(f"  {xi} -> {yi:.2f}")

# -------------------------
# Model weights (4D)
# -------------------------
W = torch.tensor([50.0, 50.0, 50.0, 50.0], requires_grad=True)

# Training settings
lr = 0.01
steps = 200
N = y.numel()

# Track history (store BEFORE update)
W_hist = []
loss_hist = []
grad_hist = []

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):
    # 1) Forward
    y_hat = X @ W

    # 2) Errors
    err = y - y_hat
    err2 = err ** 2

    # 3) Loss (MSE)
    loss = err2.mean()

    # 4) Backward (grad = dLoss/dW)
    loss.backward()

    # Save values (BEFORE update)
    W_hist.append(W.detach().clone())
    loss_hist.append(loss.item())
    grad_hist.append(W.grad.detach().clone())

    # Compute update (ΔW) from grad
    dW = -lr * W.grad.detach()
    W_next = W.detach() + dW

    # -------------------------
    # PRINT: show calculations clearly
    # -------------------------
    print(f"step {step:02d}")
    print("  Loss (MSE) BY PYTORCH: ", loss.item())

    # Loss breakdown
    sse = err2.sum().item()  # Σ e_i^2  --> Sum of Squared Errors
    mse = sse / N            # (1/N) Σ e_i^2  --> Mean Squared Error
    print("  LOSS CALCULATION:")
    print(f"    SSE = sum(error^2) = {sse:.6f}")
    print(f"    MSE(LOSS) = SSE / N = {sse:.6f} / {N} = {mse:.6f}")

    # W, grad, ΔW
    print("\n  WEIGHTS + GRADIENT UPDATE:")
    print(f"    W      = {[float(v) for v in W.detach().tolist()]}")
    print(f"    grad   = {[float(v) for v in W.grad.detach().tolist()]}   (dLoss/dW)")
    print(f"    lr     = {lr}")
    print(f"    ΔW     = {[float(v) for v in dW.tolist()]}   (ΔW = -lr * grad)")
    print(f"    W_next = {[float(v) for v in W_next.tolist()]}   (W_next = W + ΔW)")

    # Per-sample table
    print("\n  per-sample details:")
    print("  i   X                          y_true   y_pred      error(y-yhat)   error^2")
    for i, (xi, yi, ypi, ei, e2i) in enumerate(
        zip(X.tolist(), y.tolist(), y_hat.detach().tolist(), err.detach().tolist(), err2.detach().tolist()),
        start=1
    ):
        print(f"  {i:<1d}   {str(xi):<26}  {yi:6.2f}  {ypi:8.2f}   {ei:12.2f}   {e2i:9.2f}")

    print("\n" + "-" * 70 + "\n")

    # 5) Update
    with torch.no_grad():
        W += dW  # same as W -= lr * W.grad

    # 6) Reset gradient
    W.grad.zero_()

print("FINAL:")
print("  W =", [float(v) for v in W.detach().tolist()])
# print("  predictions =", (X @ W).detach().tolist())
print("  predictions =", [round(v, 4) for v in (X @ W).detach().tolist()])
print("  targets     =", y.detach().tolist())

# -------------------------
# Plot 1: Loss vs Step
# -------------------------
plt.figure()
plt.plot(range(1, steps + 1), loss_hist, marker="o")
plt.xlabel("Step")
plt.ylabel("Loss (MSE)")
plt.title("Loss vs Step (4D)")
plt.grid(True)
plt.show()

# -------------------------
# Plot 2: Weights vs Step
# -------------------------
W_hist_t = torch.stack(W_hist)  # (steps, 4)
plt.figure()
plt.plot(range(1, steps + 1), W_hist_t[:, 0].tolist(), marker="o", label="W1")
plt.plot(range(1, steps + 1), W_hist_t[:, 1].tolist(), marker="o", label="W2")
plt.plot(range(1, steps + 1), W_hist_t[:, 2].tolist(), marker="o", label="W3")
plt.plot(range(1, steps + 1), W_hist_t[:, 3].tolist(), marker="o", label="W4")
plt.xlabel("Step")
plt.ylabel("Weight value")
plt.title("Weights vs Step (4D)")
plt.grid(True)
plt.legend()
plt.show()

# -------------------------
# Plot 3: Gradients vs Step
# -------------------------
G_hist_t = torch.stack(grad_hist)  # (steps, 4)
plt.figure()
plt.plot(range(1, steps + 1), G_hist_t[:, 0].tolist(), marker="o", label="dL/dW1")
plt.plot(range(1, steps + 1), G_hist_t[:, 1].tolist(), marker="o", label="dL/dW2")
plt.plot(range(1, steps + 1), G_hist_t[:, 2].tolist(), marker="o", label="dL/dW3")
plt.plot(range(1, steps + 1), G_hist_t[:, 3].tolist(), marker="o", label="dL/dW4")
plt.xlabel("Step")
plt.ylabel("Gradient value")
plt.title("Gradients vs Step (4D)")
plt.grid(True)
plt.legend()
plt.show()