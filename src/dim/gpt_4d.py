import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from transformers import AutoTokenizer

"""
============================================================
LAW / DOCS SECTION (Tiny GPT-style Model, book-ready)
============================================================

TEXT:
  text = "HOW ARE YOU TODAY"

TOKENIZATION:
  tokenizer = GPT-2 tokenizer
  tokens = tokenizer.encode(text)

If:
  tokens = [t1, t2, t3, t4]

NEXT-TOKEN TRAINING PAIRS:
  X = [t1, t2, t3]
  y = [t2, t3, t4]

meaning:
  current token -> next token
  t1            -> t2
  t2            -> t3
  t3            -> t4

If sequence length = T:
  X.shape = (T,)
  y.shape = (T,)

============================================================
1) TOKEN EMBEDDING LAW
============================================================
Token embedding matrix:
  E_tok in R^(V x D)

where:
  V = vocabulary size
  D = embedding dimension

For token id X_i:
  tok_emb_i = E_tok[X_i]

For whole sequence:
  tok_emb = Embedding(X)

shape:
  tok_emb.shape = (T, D)

============================================================
2) POSITION EMBEDDING LAW
============================================================
Position embedding matrix:
  E_pos in R^(L x D)

where:
  L = maximum sequence length

For position p:
  pos_emb_p = E_pos[p]

For whole sequence:
  pos_emb = E_pos[positions]

shape:
  pos_emb.shape = (T, D)

============================================================
3) INPUT TO BLOCK
============================================================
Initial hidden states:
  H0 = tok_emb + pos_emb

shape:
  H0.shape = (T, D)

============================================================
4) LAYERNORM LAW
============================================================
For a vector x = [x1, x2, ..., xD]:

  mean(x) = (1/D) * sum_k x_k

  var(x) = (1/D) * sum_k (x_k - mean(x))^2

  LN(x)_k = gamma_k * (x_k - mean(x)) / sqrt(var(x) + eps) + beta_k

In PyTorch:
  LayerNorm(D)

LayerNorm is applied across the feature dimension.

============================================================
5) SELF-ATTENTION LAW
============================================================
Let H in R^(T x D)

Learnable matrices:
  W_Q in R^(D x D)
  W_K in R^(D x D)
  W_V in R^(D x D)
  W_O in R^(D x D)

Queries / Keys / Values:
  Q = H @ W_Q
  K = H @ W_K
  V = H @ W_V

shapes:
  Q.shape = (T, D)
  K.shape = (T, D)
  V.shape = (T, D)

------------------------------------------------------------
ATTENTION SCORE LAW
------------------------------------------------------------
Raw scores:
  scores = Q @ K^T

shape:
  scores.shape = (T, T)

Element form:
  score_ij = Q_i dot K_j

Scaled scores:
  scaled_scores = scores / sqrt(D)

Element form:
  scaled_score_ij = (Q_i dot K_j) / sqrt(D)

------------------------------------------------------------
CAUSAL MASK LAW
------------------------------------------------------------
In decoder-only GPT-style models, token i is allowed to attend
only to positions j <= i.

So:
  allowed:     j <= i
  forbidden:   j > i

Causal mask matrix M:

  M_ij = 0       if j <= i
  M_ij = -inf    if j > i

Masked scores:
  masked_scores = scaled_scores + M

This ensures that after softmax:
  future positions get probability 0

------------------------------------------------------------
ATTENTION WEIGHT LAW
------------------------------------------------------------
For each query position i:

                      exp(masked_score_ij)
  attn_ij = --------------------------------------------
            sum_m exp(masked_score_im)

Matrix form:
  attn = softmax(masked_scores, dim=1)

Properties:
  0 <= attn_ij <= 1
  sum_j attn_ij = 1
  attn_ij = 0 for masked future positions

------------------------------------------------------------
CONTEXT LAW
------------------------------------------------------------
Context vectors:
  context = attn @ V

shape:
  context.shape = (T, D)

Output projection:
  attn_out = context @ W_O

shape:
  attn_out.shape = (T, D)

============================================================
6) RESIDUAL CONNECTION LAW
============================================================
If block input is H:

  H_attn = H + attn_out

This is called a residual / skip connection.

============================================================
7) MLP LAW
============================================================
Learnable parameters:
  W1 in R^(D x H)
  b1 in R^(H,)
  W2 in R^(H x D)
  b2 in R^(D,)

Hidden layer:
  h1 = LN(H_attn) @ W1 + b1

Activation:
  a1 = GELU(h1)

GELU is a smooth nonlinear activation.

Output:
  mlp_out = a1 @ W2 + b2

Final residual:
  H_out = H_attn + mlp_out

============================================================
8) TRANSFORMER BLOCK LAW
============================================================
One block:

  H1 = LN1(H)
  attn_out = SelfAttention(H1)
  H2 = H + attn_out

  H3 = LN2(H2)
  mlp_out = MLP(H3)
  H_out = H2 + mlp_out

============================================================
9) OUTPUT LOGITS LAW
============================================================
Output projection:
  logits = H_out @ W_vocab^T + b_vocab

where:
  W_vocab = output linear weight
  b_vocab = output linear bias

shapes:
  W_vocab.shape = (V, D)
  b_vocab.shape = (V,)
  logits.shape  = (T, V)

Element form:
  z_ij = sum_k H_out[i, k] * W_vocab[j, k] + b_vocab[j]

============================================================
10) SOFTMAX LAW
============================================================
For logits_i = [z_i1, z_i2, ..., z_iV]:

                exp(z_ij)
  p_ij = ----------------------------
         sum_m exp(z_im)

Vector form:
  probs = softmax(logits, dim=1)

============================================================
11) PREDICTED CLASS LAW
============================================================
Predicted class:
  y_hat_i = argmax_j p_ij

Vector form:
  y_hat = argmax(probs, dim=1)

============================================================
12) TRUE-CLASS PROBABILITY LAW
============================================================
If y_i is the correct next token for position i:

  p_true_i = probs[i, y_i]

Vector form:
  p_true = probs[range(T), y]

============================================================
13) CROSS-ENTROPY LAW
============================================================
Per-token Cross-Entropy:
  CE_i = -log(p_true_i)

Full form of CE_SUM:
  CE_SUM = Sum of Cross-Entropy
         = sum_i CE_i
         = sum_i [-log(p_true_i)]

Full form of CE_MEAN:
  CE_MEAN = Mean Cross-Entropy
          = CE_SUM / T
          = (1/T) * sum_i [-log(p_true_i)]

PyTorch:
  loss = CrossEntropyLoss(logits, y)

============================================================
14) GRADIENT LAW
============================================================
For any learnable parameter P:
  grad_P = d(Loss) / dP

Examples:
  E_tok, E_pos,
  W_Q, W_K, W_V, W_O,
  W1, b1, W2, b2,
  LN1 gamma/beta, LN2 gamma/beta,
  W_vocab, b_vocab

============================================================
15) GRADIENT DESCENT UPDATE LAW
============================================================
For any parameter P:
  ΔP    = -lr * grad_P
  P_new = P_old + ΔP

same as:
  P_new = P_old - lr * grad_P

============================================================
16) WHY torch.no_grad() ?
============================================================
We use:
  with torch.no_grad():
      parameter += Δparameter

meaning:
  update parameter values WITHOUT adding the update operation
  itself into the autograd graph

============================================================
17) WHY grad.zero_() ?
============================================================
PyTorch accumulates gradients by default.

So after updating:
  parameter.grad.zero_()

meaning:
  reset old gradients to 0 so next step starts fresh

============================================================
18) WHY loss.backward()
============================================================
We use:
  loss.backward()

meaning:
  compute gradients of the loss with respect to all learnable
  parameters that participated in the forward computation graph

In math:
  if Loss = L(P1, P2, ..., Pn)

then backward computes:
  grad_P1 = d(Loss) / dP1
  grad_P2 = d(Loss) / dP2
  ...
  grad_Pn = d(Loss) / dPn

In this model, examples of learnable parameters are:
  E_tok, E_pos,
  W_Q, W_K, W_V, W_O,
  W1, b1, W2, b2,
  LN1 weight/bias, LN2 weight/bias,
  out_linear W_vocab, out_linear b_vocab

After:
  loss.backward()

PyTorch stores the computed gradients in:
  parameter.grad

Example:
  W_Q.grad
  W1.grad
  out_linear.weight.grad

Why needed:
  without gradients, the model does not know
  how each parameter should change to reduce the loss

So the training flow is:

  1) forward pass:
     compute logits, probs, loss

  2) backward pass:
     loss.backward()
     -> compute all gradients

  3) update step:
     parameter = parameter - lr * parameter.grad

Chain rule meaning:
  backward uses the chain rule of calculus to propagate
  the loss gradient from the output layer back through
  all earlier layers

Compact law:
  if Loss depends on parameter P,

  grad_P = d(Loss) / dP

PyTorch command:
  loss.backward()

Important:
  PyTorch accumulates gradients by default
  so gradients are usually reset after the update step
  using:
      parameter.grad.zero_()
============================================================

4D gradient

grad f = (partial f / partial x, partial f / partial y, partial f / partial z, partial f / partial w)
grad f = (df/dx, df/dy, df/dz, df/dw)

Meaning:
The gradient of f is a 4D vector made from the partial derivatives of f
with respect to x, y, z, and w.

Each part shows how f changes when only one variable changes:

- df/dx: change in f with respect to x
- df/dy: change in f with respect to y
- df/dz: change in f with respect to z
- df/dw: change in f with respect to w

So the gradient is a vector of slopes, one slope for each variable.

"""

# -------------------------
# 1) GPT-2 TOKENIZER
# -------------------------
tokenizer = AutoTokenizer.from_pretrained("gpt2")

text = "HOW ARE YOU TODAY"
tokens = tokenizer.encode(text)

# -------------------------
# 2) X -> y
# -------------------------
X = torch.tensor(tokens[:-1], dtype=torch.long)   # current token ids
y = torch.tensor(tokens[1:], dtype=torch.long)    # next token ids
T = y.numel()

print("DATA (X -> y):")
for xi, yi in zip(X.tolist(), y.tolist()):
    print(f"  {xi} ({repr(tokenizer.decode([xi]))}) -> {yi} ({repr(tokenizer.decode([yi]))})")

# -------------------------
# 3) MODEL SIZES
# -------------------------
vocab_size = tokenizer.vocab_size   # 50257
d_model = 4
d_hidden = 8
max_len = 16

# -------------------------
# 4) PARAMETERS
# -------------------------
# Token embedding
tok_embedding = nn.Embedding(vocab_size, d_model)

# Position embedding
pos_embedding = nn.Embedding(max_len, d_model)

# LayerNorm parameters are inside LayerNorm modules
ln1 = nn.LayerNorm(d_model)
ln2 = nn.LayerNorm(d_model)

# Self-attention weights
W_Q = nn.Parameter(torch.randn(d_model, d_model) * 0.1)
W_K = nn.Parameter(torch.randn(d_model, d_model) * 0.1)
W_V = nn.Parameter(torch.randn(d_model, d_model) * 0.1)
W_O = nn.Parameter(torch.randn(d_model, d_model) * 0.1)

# MLP weights
W1 = nn.Parameter(torch.randn(d_model, d_hidden) * 0.1)
b1 = nn.Parameter(torch.zeros(d_hidden))
W2 = nn.Parameter(torch.randn(d_hidden, d_model) * 0.1)
b2 = nn.Parameter(torch.zeros(d_model))

# Output projection
out_linear = nn.Linear(d_model, vocab_size)

# -------------------------
# 5) TRAINING SETTINGS
# -------------------------
lr = 0.05
steps = 5

# -------------------------
# 6) HISTORY
# -------------------------
loss_hist = []

def fmt_matrix(t):
    return [[round(float(v), 6) for v in row] for row in t.tolist()]

def fmt_vector(t):
    return [round(float(v), 6) for v in t.tolist()]

print("\nTRAINING STEPS:\n")

for step in range(1, steps + 1):
    # ========================================================
    # 1) TOKEN + POSITION EMBEDDING
    # ========================================================
    positions = torch.arange(T, dtype=torch.long)

    # tok_emb[i] = E_tok[X_i]
    tok_emb = tok_embedding(X)                 # shape: (T, D)

    # pos_emb[i] = E_pos[position_i]
    pos_emb = pos_embedding(positions)         # shape: (T, D)

    # H0 = tok_emb + pos_emb
    H = tok_emb + pos_emb                      # shape: (T, D)

    # ========================================================
    # 2) BLOCK PART A: LAYERNORM + SELF-ATTENTION
    # ========================================================
    # H_ln1 = LN1(H)
    H_ln1 = ln1(H)                             # shape: (T, D)

    # Q = H_ln1 @ W_Q
    # K = H_ln1 @ W_K
    # V = H_ln1 @ W_V
    Q = H_ln1 @ W_Q                            # shape: (T, D)
    K = H_ln1 @ W_K                            # shape: (T, D)
    V = H_ln1 @ W_V                            # shape: (T, D)

    # scores = Q @ K^T
    scores = Q @ K.T                           # shape: (T, T)

    # scaled_scores = scores / sqrt(D)
    scaled_scores = scores / math.sqrt(d_model)

    # --------------------------------------------------------
    # CAUSAL MASK CONSTRUCTION
    # --------------------------------------------------------
    # mask[i, j] = True  if j > i   (future position, forbidden)
    # mask[i, j] = False if j <= i  (past/current position, allowed)
    #
    # upper triangular part above the diagonal = future positions
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)

    # masked_scores[i, j] = scaled_scores[i, j] if j <= i
    # masked_scores[i, j] = -inf                if j > i
    masked_scores = scaled_scores.masked_fill(causal_mask, float('-inf'))

    # attn = softmax(masked_scores, dim=1)
    attn = torch.softmax(masked_scores, dim=1)   # shape: (T, T)

    # context = attn @ V
    context = attn @ V                           # shape: (T, D)

    # attn_out = context @ W_O
    attn_out = context @ W_O                     # shape: (T, D)

    # residual connection:
    # H_attn = H + attn_out
    H_attn = H + attn_out                        # shape: (T, D)

    # ========================================================
    # 3) BLOCK PART B: LAYERNORM + MLP
    # ========================================================
    # H_ln2 = LN2(H_attn)
    H_ln2 = ln2(H_attn)                          # shape: (T, D)

    # h1 = H_ln2 @ W1 + b1
    h1 = H_ln2 @ W1 + b1                         # shape: (T, H)

    # a1 = GELU(h1)
    a1 = torch.nn.functional.gelu(h1)           # shape: (T, H)

    # mlp_out = a1 @ W2 + b2
    mlp_out = a1 @ W2 + b2                       # shape: (T, D)

    # residual connection:
    # H_out = H_attn + mlp_out
    H_out = H_attn + mlp_out                     # shape: (T, D)

    # ========================================================
    # 4) OUTPUT LOGITS
    # ========================================================
    # logits = H_out @ W_vocab^T + b_vocab
    logits = out_linear(H_out)                   # shape: (T, V)

    # probs = softmax(logits, dim=1)
    probs = torch.softmax(logits, dim=1)         # shape: (T, V)

    # y_hat = argmax(probs, dim=1)
    y_hat = torch.argmax(probs.detach(), dim=1)  # shape: (T,)

    # p_true = probs[range(T), y]
    p_true = probs[torch.arange(T), y]           # shape: (T,)

    # CE_i = -log(p_true_i)
    ce_per_token = -torch.log(p_true)            # shape: (T,)

    # CE_SUM = Sum of Cross-Entropy
    ce_sum = ce_per_token.sum()

    # CE_MEAN = Mean Cross-Entropy
    ce_mean = ce_sum / T

    # PyTorch built-in
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, y)

    # ========================================================
    # 5) BACKWARD
    # ========================================================
    loss.backward()
    loss_hist.append(loss.item())

    # ========================================================
    # 6) CURRENT PARAMETERS / GRADIENTS
    # ========================================================
    # Small matrices: print full values
    cur_WQ = W_Q.detach().clone()
    cur_WK = W_K.detach().clone()
    cur_WV = W_V.detach().clone()
    cur_WO = W_O.detach().clone()
    cur_W1 = W1.detach().clone()
    cur_b1 = b1.detach().clone()
    cur_W2 = W2.detach().clone()
    cur_b2 = b2.detach().clone()

    grad_WQ = W_Q.grad.detach().clone()
    grad_WK = W_K.grad.detach().clone()
    grad_WV = W_V.grad.detach().clone()
    grad_WO = W_O.grad.detach().clone()
    grad_W1 = W1.grad.detach().clone()
    grad_b1 = b1.grad.detach().clone()
    grad_W2 = W2.grad.detach().clone()
    grad_b2 = b2.grad.detach().clone()

    # Big matrices: print shape + selected rows
    cur_tok_E = tok_embedding.weight.detach()
    cur_pos_E = pos_embedding.weight.detach()
    cur_W_vocab = out_linear.weight.detach()
    cur_b_vocab = out_linear.bias.detach()

    grad_tok_E = tok_embedding.weight.grad.detach()
    grad_pos_E = pos_embedding.weight.grad.detach()
    grad_W_vocab = out_linear.weight.grad.detach()
    grad_b_vocab = out_linear.bias.grad.detach()

    # LayerNorm parameters
    ln1_w = ln1.weight.detach().clone()
    ln1_b = ln1.bias.detach().clone()
    ln2_w = ln2.weight.detach().clone()
    ln2_b = ln2.bias.detach().clone()

    grad_ln1_w = ln1.weight.grad.detach().clone()
    grad_ln1_b = ln1.bias.grad.detach().clone()
    grad_ln2_w = ln2.weight.grad.detach().clone()
    grad_ln2_b = ln2.bias.grad.detach().clone()

    # ========================================================
    # 7) COMPUTE UPDATES
    # ========================================================
    dWQ = -lr * grad_WQ
    dWK = -lr * grad_WK
    dWV = -lr * grad_WV
    dWO = -lr * grad_WO
    dW1 = -lr * grad_W1
    db1 = -lr * grad_b1
    dW2 = -lr * grad_W2
    db2 = -lr * grad_b2

    d_tok_E = -lr * grad_tok_E
    d_pos_E = -lr * grad_pos_E
    d_W_vocab = -lr * grad_W_vocab
    d_b_vocab = -lr * grad_b_vocab

    d_ln1_w = -lr * grad_ln1_w
    d_ln1_b = -lr * grad_ln1_b
    d_ln2_w = -lr * grad_ln2_w
    d_ln2_b = -lr * grad_ln2_b

    # ========================================================
    # 8) PRINT
    # ========================================================
    print(f"step {step:02d}")
    print("  Loss (CrossEntropy) BY PYTORCH:", loss.item())

    print("  LOSS CALCULATION:")
    print(f"    CE_SUM  = Sum of Cross-Entropy = sum(-log(p_true)) = {ce_sum.item():.6f}")
    print(f"    CE_MEAN = Mean Cross-Entropy = CE_SUM / T = {ce_sum.item():.6f} / {T} = {ce_mean.item():.6f}")
    print(f"    PyTorch CrossEntropyLoss(logits, y) = {loss.item():.6f}")

    print("\n  SHAPES:")
    print(f"    H.shape              = {tuple(H.shape)}")
    print(f"    Q.shape              = {tuple(Q.shape)}")
    print(f"    K.shape              = {tuple(K.shape)}")
    print(f"    V.shape              = {tuple(V.shape)}")
    print(f"    scores.shape         = {tuple(scores.shape)}")
    print(f"    masked_scores.shape  = {tuple(masked_scores.shape)}")
    print(f"    attn.shape           = {tuple(attn.shape)}")
    print(f"    context.shape        = {tuple(context.shape)}")
    print(f"    h1.shape             = {tuple(h1.shape)}")
    print(f"    mlp_out.shape        = {tuple(mlp_out.shape)}")
    print(f"    logits.shape         = {tuple(logits.shape)}")
    print(f"    probs.shape          = {tuple(probs.shape)}")

    print("\n  CAUSAL MASK:")
    print(f"    causal_mask = {causal_mask.tolist()}")
    print(f"    scores        = {fmt_matrix(scores.detach())}")
    print(f"    scaled_scores = {fmt_matrix(scaled_scores.detach())}")
    print(f"    masked_scores = {fmt_matrix(masked_scores.detach())}")
    print(f"    attn          = {fmt_matrix(attn.detach())}")

    print("\n  FULL SELF-ATTENTION WEIGHTS:")
    print(f"    W_Q      = {fmt_matrix(cur_WQ)}")
    print(f"    grad_W_Q = {fmt_matrix(grad_WQ)}")
    print(f"    ΔW_Q     = {fmt_matrix(dWQ)}")

    print(f"\n    W_K      = {fmt_matrix(cur_WK)}")
    print(f"    grad_W_K = {fmt_matrix(grad_WK)}")
    print(f"    ΔW_K     = {fmt_matrix(dWK)}")

    print(f"\n    W_V      = {fmt_matrix(cur_WV)}")
    print(f"    grad_W_V = {fmt_matrix(grad_WV)}")
    print(f"    ΔW_V     = {fmt_matrix(dWV)}")

    print(f"\n    W_O      = {fmt_matrix(cur_WO)}")
    print(f"    grad_W_O = {fmt_matrix(grad_WO)}")
    print(f"    ΔW_O     = {fmt_matrix(dWO)}")

    print("\n  FULL MLP WEIGHTS:")
    print(f"    W1      = {fmt_matrix(cur_W1)}")
    print(f"    grad_W1 = {fmt_matrix(grad_W1)}")
    print(f"    ΔW1     = {fmt_matrix(dW1)}")

    print(f"\n    b1      = {fmt_vector(cur_b1)}")
    print(f"    grad_b1 = {fmt_vector(grad_b1)}")
    print(f"    Δb1     = {fmt_vector(db1)}")

    print(f"\n    W2      = {fmt_matrix(cur_W2)}")
    print(f"    grad_W2 = {fmt_matrix(grad_W2)}")
    print(f"    ΔW2     = {fmt_matrix(dW2)}")

    print(f"\n    b2      = {fmt_vector(cur_b2)}")
    print(f"    grad_b2 = {fmt_vector(grad_b2)}")
    print(f"    Δb2     = {fmt_vector(db2)}")

    print("\n  LAYERNORM PARAMETERS:")
    print(f"    ln1.weight      = {fmt_vector(ln1_w)}")
    print(f"    grad ln1.weight = {fmt_vector(grad_ln1_w)}")
    print(f"    ln1.bias        = {fmt_vector(ln1_b)}")
    print(f"    grad ln1.bias   = {fmt_vector(grad_ln1_b)}")

    print(f"\n    ln2.weight      = {fmt_vector(ln2_w)}")
    print(f"    grad ln2.weight = {fmt_vector(grad_ln2_w)}")
    print(f"    ln2.bias        = {fmt_vector(ln2_b)}")
    print(f"    grad ln2.bias   = {fmt_vector(grad_ln2_b)}")

    print("\n  BIG MATRICES (shape + selected rows only):")
    print(f"    tok_embedding.weight.shape = {tuple(cur_tok_E.shape)}")
    print(f"    pos_embedding.weight.shape = {tuple(cur_pos_E.shape)}")
    print(f"    out_linear.weight.shape    = {tuple(cur_W_vocab.shape)}")
    print(f"    out_linear.bias.shape      = {tuple(cur_b_vocab.shape)}")

    selected_token_ids = X.tolist()
    selected_pos_ids = positions.tolist()

    print("\n    Selected token embedding rows:")
    for tid in selected_token_ids:
        print(f"      E_tok[{tid}] = {[round(float(v), 6) for v in cur_tok_E[tid].tolist()]}")
        print(f"      grad         = {[round(float(v), 6) for v in grad_tok_E[tid].tolist()]}")

    print("\n    Selected position embedding rows:")
    for pid in selected_pos_ids:
        print(f"      E_pos[{pid}] = {[round(float(v), 6) for v in cur_pos_E[pid].tolist()]}")
        print(f"      grad         = {[round(float(v), 6) for v in grad_pos_E[pid].tolist()]}")

    print("\n    Selected output weight rows for target tokens:")
    for tid in y.tolist():
        print(f"      W_vocab[{tid}] = {[round(float(v), 6) for v in cur_W_vocab[tid].tolist()]}")
        print(f"      grad           = {[round(float(v), 6) for v in grad_W_vocab[tid].tolist()]}")

    print("\n  per-token details:")
    print("  i   X(token)            y_true(next)        y_pred(next)        p_true      CE_i=-log(p_true)")
    for i, (xi, yi, ypi, pti, cei) in enumerate(
        zip(X.tolist(), y.tolist(), y_hat.tolist(), p_true.detach().tolist(), ce_per_token.detach().tolist()),
        start=1
    ):
        print(
            f"  {i:<1d}   {str((xi, repr(tokenizer.decode([xi])))):<20} "
            f"{str((yi, repr(tokenizer.decode([yi])))):<20} "
            f"{str((ypi, repr(tokenizer.decode([ypi])))):<20} "
            f"{pti:10.6f}   {cei:12.6f}"
        )

    print("\n" + "-" * 100 + "\n")

    # ========================================================
    # 9) UPDATE
    # ========================================================
    with torch.no_grad():
        tok_embedding.weight += d_tok_E
        pos_embedding.weight += d_pos_E

        W_Q += dWQ
        W_K += dWK
        W_V += dWV
        W_O += dWO

        W1 += dW1
        b1 += db1
        W2 += dW2
        b2 += db2

        ln1.weight += d_ln1_w
        ln1.bias += d_ln1_b
        ln2.weight += d_ln2_w
        ln2.bias += d_ln2_b

        out_linear.weight += d_W_vocab
        out_linear.bias += d_b_vocab

    # ========================================================
    # 10) RESET GRADIENTS
    # ========================================================
    tok_embedding.weight.grad.zero_()
    pos_embedding.weight.grad.zero_()

    W_Q.grad.zero_()
    W_K.grad.zero_()
    W_V.grad.zero_()
    W_O.grad.zero_()

    W1.grad.zero_()
    b1.grad.zero_()
    W2.grad.zero_()
    b2.grad.zero_()

    ln1.weight.grad.zero_()
    ln1.bias.grad.zero_()
    ln2.weight.grad.zero_()
    ln2.bias.grad.zero_()

    out_linear.weight.grad.zero_()
    out_linear.bias.grad.zero_()

# -------------------------
# FINAL
# -------------------------
with torch.no_grad():
    positions = torch.arange(T, dtype=torch.long)
    H = tok_embedding(X) + pos_embedding(positions)
    H_ln1 = ln1(H)
    Q = H_ln1 @ W_Q
    K = H_ln1 @ W_K
    V = H_ln1 @ W_V
    scores = Q @ K.T
    scaled_scores = scores / math.sqrt(d_model)
    causal_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    masked_scores = scaled_scores.masked_fill(causal_mask, float('-inf'))
    attn = torch.softmax(masked_scores, dim=1)
    context = attn @ V
    attn_out = context @ W_O
    H_attn = H + attn_out
    H_ln2 = ln2(H_attn)
    h1 = H_ln2 @ W1 + b1
    a1 = torch.nn.functional.gelu(h1)
    mlp_out = a1 @ W2 + b2
    H_out = H_attn + mlp_out
    logits = out_linear(H_out)
    probs = torch.softmax(logits, dim=1)
    pred_ids = torch.argmax(probs, dim=1)

print("FINAL:")
print("  X =", X.tolist())
print("  predictions =", pred_ids.tolist())
print("  targets     =", y.tolist())
print("  X text       =", [repr(tokenizer.decode([v])) for v in X.tolist()])
print("  predictions  =", [repr(tokenizer.decode([v])) for v in pred_ids.tolist()])
print("  targets      =", [repr(tokenizer.decode([v])) for v in y.tolist()])

# -------------------------
# PLOT: LOSS VS STEP
# -------------------------
actual_steps = len(loss_hist)

plt.figure()
plt.plot(range(1, actual_steps + 1), loss_hist, marker="o")
plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Loss vs Step (Tiny GPT-style Model with Causal Mask)")
plt.grid(True)
plt.show()