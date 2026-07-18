"""
https://chatgpt.com/c/699bfe0c-aca0-8321-8ed8-6292d85cbbc0

Is slope a single point? No. The derivative (slope value) is a single number evaluated at a specific point (in 1D).
A slope (derivative) is defined at a specific point. If W changes → slope changes.

Toy Simple model:
----------------------------
L(W) == Linear curve --> f(x)
W = the model
At each W:
  - There is one slope
  - That slope is one number
  - Each weight has its own slope.
  - So gradient = single number.


TinyGPT:
-------------------------------------
θ = the model (all parameters together)
L(θ) = many weights where θ=(W1​,W2​,W3​,...,Wn​)
It is a high-dimensional surface.

What is “W” in TinyGPT?
  - “W (the model weights)” = all parameters
  - tok_emb.weight
  - pos_emb.weight
  - every block’s attention + MLP + layernorm params
  - ln_f.*
  - head.weight
  So θ = {all tensors you printed}.

🔥 Intuition

  Toy model:
    - You're on a hill line.
    - You look at slope.
    - You step downhill.

  TinyGPT:
    - You're on a mountain landscape (millions of dimensions).
    - You compute steepest(সবচেয়ে খাড়া) direction.
    - You step downhill in that direction.

| -------------- | ---------------------------- |
| Simple Example | TinyGPT                      |
| -------------- | ---------------------------- |
| W              | θ (all model parameters)     |
| One number     | Millions of tensors          |
| ŷ = W x        | Logits = f_θ(x)              |
| Update W       | Update θ                     |
| dLoss/dW       | ∇_θ Loss                     |
| W = W - lr*g   | θ = θ - lr * ∇_θ Loss        |
| -------------- | ---------------------------- |

# 🔥 Big Picture

Toy model:

* One linear transformation
* No interaction
* No depth
* No non-linearity

TinyGPT:

* Attention → handles relationships
* MLP → adds non-linearity
* Blocks → add depth
* Embeddings → convert tokens to vectors


The extra parts (attention, MLP, blocks) exist because:

The toy model can only learn straight lines.

TinyGPT must learn language, which requires:
  - Context interaction
  - Non-linear reasoning
  - Deep hierarchical processing
  - Same gradient rule.
  - More expressive structure.



-------------------------------------------
    Loss (Y)
    ^
    |        *
    |      *
    |    *
    |  *
    | *
    +------------------> W (X)

    If gradient > 0
       dLoss/dW > 0
    Means:
       - As W increases → Loss increases
       - We are going uphill ↗
       - So to reduce loss:
       - Move W left (decrease W)

    If gradient < 0
        dLoss/dW < 0
    Means:
      - As W increases → Loss decreases
      - We are going downhill ↘
      - So to reduce loss:
      - Move W right (increase W)

      If gradient = 0
        Slope = 0
        We are at bottom (or top).
        No movement.


      # Summary
      1 curve (1D slice)
      → Change 1 weight value
      → 1 direction
      → Loss becomes L(θ1)

      2D surface
      → Change 2 weight values
      → 2 directions
      → Loss becomes L(θ1, θ2)

      N-D surface
      → Change N weight values
      → N directions
      → Loss becomes L(θ1, θ2, ..., θN)

      There is only ONE loss function.

    Prediction depends entirely on the weight values.
    predictions law y = wx
    if x = 3, w = 2 then prediction = 2.3(w.x) = 6

    TinyGPT:
      - One token embedding = 256 weights. here demension = 256, token=one word
      - Loss lives in 256-dimensional space.
      - You can view 256 different 1D curve slices.
      - But there is only ONE 256-D surface.
      - Does that mean there are 256 embedding axes(e1, e2..eN) and weight axes(w1, w2..wN) there? Yes, here N=256

   One token 256 dimensions:
     - 256 embedding axes:
     - 256 weight axes
     - Here all Axes in parameter space

   Meaning:
    - Each axis corresponds to changing one embedding weight value.

🔵 Embedding Exists Only Once
  For TinyGPT:
    Layer -1 = Embedding layer where have 256 embedding axes and 256 weight axes
    Layer 1–6 = Transformer blocks

  For each layer:
    Wq: 256 × 256
    Wk: 256 × 256
    Wv: 256 × 256
    Wo: 256 × 256
    MLP W1: 256 × 1024
    MLP W2: 1024 × 256
    LayerNorm params
    So each layer adds new weight axes, but they are not embedding axes.

  For full TinyGPT:


    Parameter axes =

    Embedding axes
    + Layer1 weight axes
    + Layer2 weight axes
    + ...
    + Layer6 weight axes
    + Output head axes

    Total axes ≈ 30 million (in your config).

    Step 1:
    one token = 256 weight axis and 256 embedding axis, So embedding layer parameters are large (e.g. 50k × 256). --> vocab_size×256

    Step 2 — Now the 1st Transformer Layer --> Layer1
    Important:
    The 1st transformer layer does NOT contain embedding parameters.
    It contains:
      - Attention weights
      - MLP weights
      - LayerNorm weights
      So forget embedding for this layer.

    Step 3 — Parameters in 1st Transformer Layer

    Using your config:
      d_model = 256
      n_heads = 8
      expansion = 4

      🔹 Attention
        Parameters = 256×(3×256) = 256×768 = 196,608
        proj matrix = 256×256 = 65,536
        Attention Total = 196,608+65,536=262,144

      🔹 MLP
        d_ff = 4 × 256 = 1024
        fc 1 = 256×1024+1024=263,168
        fc 2 = 1024×256+256=262,400
        MLP total: 263,168+262,400=525,568

     🔹 LayerNorm
      Each LN:
        256 weight + 256 bias = 512
      Two LNs: 512×2=1,024

     Step 4 —
       Total Parameters in 1st Layer = 262,144 + 525,568 + 1,024 = 788,736

    Final Answer:

    For the 1st Transformer layer:
      Parameters = 788,736
      Axes in parameter space = 788,736

    Important Clarification

    For 1st layer:
    ❌ Not 256 axes
    ❌ Not embedding axes
    ✔ 788,736 parameter axes

    Embedding layer is separate.

    For 788,736 parameter axes — who is x axis? who is y axis?
      - There is no fixed x or y axis like in 2D graphs.

    🔵 Important Distinction

      Do not confuse:
          - Embedding feature axes (256-d vector space)
        with
         - Parameter axes (788,736-d weight space)
        They are different spaces.

    🔥 Final Clear Answer

      For the 1st Transformer layer:
          - There are 788,736 parameter axes.
          - Each axis corresponds to one weight or bias.
          - There is no special x or y.
          - When we draw graphs, we artificially choose 1 or 2 axes to visualize.


        Here:
            x-axis = θ₁
            y-axis = θ₂
            z-axis = Loss

         Loss
          ^
          |
          |
          +-----------> θ₁   (x-axis)
         /
        /
      θ₂            (y-axis)

      🔴 In Real 788,736-D Space

      There is no real “x” and “y”.

      Instead:

      Axis 1  = θ₁
      Axis 2  = θ₂
      Axis 3  = θ₃
      ...
      Axis 788,736 = θ₇₈₈₇₃₆

      Loss lives over all of them: L(θ₁,θ₂,θ₃,...,θ₇₈₈₇₃₆​)

      The function lives in: --> N = 788,736
        N + 1 dimensions
        (N weight axes + 1 loss axis)

      🔥 Final Clean Rule--> This is not a "graph" like 3D plot.
        1 varying weight  → 2D graph (curve)
        2 varying weights → 3D graph (surface)
        3 varying weights → 4D object
        4 varying weights → 5D object
        N varying weights → (N+1)-D object

    🟢 What “32B parameters” means --> 32B D object --> This is not a "graph" like 3D plot.
        If a model has: 32B parameters
        That means: 32,000,000,000 trainable numbers
        Each parameter = 1 axis in parameter space.

      Current θ vector (32B numbers)
      Current loss (1 number)
      Gradient (32B numbers)

    """


import torch

# -------------------------
# Data: 4 examples (input -> target)
# y = 2x
# -------------------------
x = torch.tensor([1., 2., 3., 4.])   # inputs
y = torch.tensor([2., 4., 6., 8.])   # targets

print("DATA (input -> target):")
for xi, yi in zip(x.tolist(), y.tolist()):
    print(f"  {xi:.0f} -> {yi:.0f}")

# -------------------------
# gradient = নতিমাত্রা,  slope = ঢাল or নতি, descent = বংশধরগণ
# One-parameter model: y_hat = W * x
# model = one weight W
# training = adjusting that one weight
# In real neural nets (TinyGPT):
#  - the “model” is millions of parameters (matrices like Wq, Wk, Wv, W1, W2, embeddings…)
#  - each one is like a W, just many of them.
# -------------------------
W = torch.tensor(200.0, requires_grad=True)  # start weight --> It can be any number (0.5, 0.0, 1.2, -3.0…) --> Is it the model? Yes
print("  W =", W)

lr = 0.1
steps = 10

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):

    # 1) Forward (prediction)
    y_hat = W * x

    # -------------------------
    # 2) Measure error (loss) - MSE
    #    MSE = mean((y - y_hat)^2)
    # -------------------------
    loss = torch.mean((y - y_hat) ** 2)

    # 3) Backward (gradient) --> Compute gradient dLoss/dW
    loss.backward()

    # Show input -> target -> (prediction)
    pairs = []
    for xi, yi, ypi in zip(x.tolist(), y.tolist(), y_hat.detach().tolist()):
        pairs.append(f"{xi:.0f}->{yi:.0f} (pred {ypi:.2f})")

    print(
        f"step {step:02d} | W={W.item():.4f} | loss={loss.item():.4f} | grad={W.grad.item():.4f}\n"
        f"  " + " | ".join(pairs)
    )
    print()

    # 4) Update W
    with torch.no_grad():
        W -= lr * W.grad

    # 5) Reset grad (important!)
    W.grad.zero_()

print("\nFINAL:")
print("  W =", W)
print("  W =", W.item())
print("  predictions =", (W * x).tolist()) # predictions law y = wx