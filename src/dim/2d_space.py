import torch

# -------------------------
# Data: 4 examples (2D input -> scalar target)
# true rule: y = 2*x1 + 3*x2
# -------------------------
X = torch.tensor([
    [1., 0.],
    [0., 1.],
    [1., 1.],
    [2., 1.],
])  # shape (N, 2)

y = torch.tensor([2., 3., 5., 7.])  # targets, shape (N,)

print("DATA (x1,x2 -> y):")
for xi, yi in zip(X.tolist(), y.tolist()):
    print(f"  {xi} -> {yi:.0f}")

# -------------------------
# 2D model: y_hat = X @ W
# W has 2 parameters (w1, w2)
# -------------------------
W = torch.tensor([200.0, -100.0], requires_grad=True)  # start anywhere
print("\nINIT W =", W.tolist())

lr = 0.05
steps = 10

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):

    # 1) Forward
    y_hat = X @ W  # (N,2)@(2,) -> (N,)

    # 2) Loss (MSE)
    loss = torch.mean((y - y_hat) ** 2)

    # 3) Backward: gradients dLoss/dW1, dLoss/dW2
    loss.backward()

    # Print predictions
    pairs = []
    for xi, yi, ypi in zip(X.tolist(), y.tolist(), y_hat.detach().tolist()):
        pairs.append(f"{xi}->{yi:.0f} (pred {ypi:.2f})")

    print(
        f"step {step:02d} | W=[{W[0].item():.4f}, {W[1].item():.4f}] "
        f"| loss={loss.item():.4f} | grad=[{W.grad[0].item():.4f}, {W.grad[1].item():.4f}]\n"
        f"  " + " | ".join(pairs)
    )
    print()

    # 4) Update W
    with torch.no_grad():
        W -= lr * W.grad

    # 5) Reset grad
    W.grad.zero_()

print("\nFINAL:")
print("  W =", W.tolist())
print("  predictions =", (X @ W).tolist())