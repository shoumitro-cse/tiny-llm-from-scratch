import torch

# -------------------------
# N-D dynamic version (exact same style as your 5D code)
# true rule: y = sum_i ( (i+2) * x_i )  => weights = [2,3,4,...,N+1]
# -------------------------
N = 7                 # <-- change this (2,3,4,5,10,...)
lr = 0.05
steps = 10

# Build data: e1..eN plus all-ones (same pattern as 5D example)
X = torch.eye(N)                      # (N,N)
X = torch.cat([X, torch.ones(1, N)], dim=0)  # (N+1,N)

W_true = torch.arange(2.0, 2.0 + N)   # (N,) = [2,3,...,N+1]
y = X @ W_true                        # (N+1,)

print(f"DATA (x1..x{N} -> y):")
for xi, yi in zip(X.tolist(), y.tolist()):
    print(f"  {xi} -> {yi:.0f}")

# Initialize learnable weights (start anywhere, like your 5D example)
W = torch.tensor([200.0, -100.0, 50.0, -25.0, 10.0], requires_grad=True) if N == 5 else \
    (torch.randn(N) * 100.0).requires_grad_()

print("\nINIT W =", W.tolist())

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):

    # 1) Forward
    y_hat = X @ W  # (N+1,N)@(N,) -> (N+1,)

    # 2) Loss (MSE)
    loss = torch.mean((y - y_hat) ** 2)

    # 3) Backward
    loss.backward()

    # Print predictions (same style)
    pairs = []
    for xi, yi, ypi in zip(X.tolist(), y.tolist(), y_hat.detach().tolist()):
        pairs.append(f"{xi}->{yi:.0f} (pred {ypi:.2f})")

    w_str = ", ".join([f"{W[i].item():.4f}" for i in range(N)])
    g_str = ", ".join([f"{W.grad[i].item():.4f}" for i in range(N)])

    print(
        f"step {step:02d} | W=[{w_str}] | loss={loss.item():.4f} | grad=[{g_str}]\n"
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
print("  W_true =", W_true.tolist())
print("  predictions =", (X @ W).tolist())