import torch

# -------------------------
# Data: 6 examples (5D input -> scalar target)
# true rule: y = 2*x1 + 3*x2 + 4*x3 + 5*x4 + 6*x5
# -------------------------
X = torch.tensor([
    [1., 0., 0., 0., 0.],
    [0., 1., 0., 0., 0.],
    [0., 0., 1., 0., 0.],
    [0., 0., 0., 1., 0.],
    [0., 0., 0., 0., 1.],
    [1., 1., 1., 1., 1.],
])  # shape (N, 5)

y = torch.tensor([2., 3., 4., 5., 6., 20.])  # targets, shape (N,)

print("DATA (x1,x2,x3,x4,x5 -> y):")
for xi, yi in zip(X.tolist(), y.tolist()):
    print(f"  {xi} -> {yi:.0f}")

# -------------------------
# 5D model: y_hat = X @ W
# W has 5 parameters (w1, w2, w3, w4, w5)
# -------------------------
W = torch.tensor([200.0, -100.0, 50.0, -25.0, 10.0], requires_grad=True)  # start anywhere
print("\nINIT W =", W.tolist())

lr = 0.05
steps = 10

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):

    # 1) Forward
    y_hat = X @ W  # (N,5)@(5,) -> (N,)

    # 2) Loss (MSE)
    loss = torch.mean((y - y_hat) ** 2)

    # 3) Backward: gradients dLoss/dW1..dLoss/dW5
    loss.backward()

    # Print predictions
    pairs = []
    for xi, yi, ypi in zip(X.tolist(), y.tolist(), y_hat.detach().tolist()):
        pairs.append(f"{xi}->{yi:.0f} (pred {ypi:.2f})")

    print(
        f"step {step:02d} | W=[{W[0].item():.4f}, {W[1].item():.4f}, {W[2].item():.4f}, {W[3].item():.4f}, {W[4].item():.4f}] "
        f"| loss={loss.item():.4f} | grad=[{W.grad[0].item():.4f}, {W.grad[1].item():.4f}, {W.grad[2].item():.4f}, {W.grad[3].item():.4f}, {W.grad[4].item():.4f}]\n"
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