"""
how optimize weight through MLP
for step in range(1, pre_steps + 1):
     Block -->  MLP

------------------- Axis and D space------------------------------------------
one token = 5 dim
x = (x1, x2, x3, x4, x5) here one token = x, and x1..5 = 5 dim

| Dimension | Coordinates Needed | Space    |
| --------- | ------------------ | -------- |
| 1D        | (x)                | line     |
| 2D        | (x, y)             | plane    |
| 3D        | (x, y, z)          | 3D space |
| 4D        | (x, y, z, w)       | 4D space |
| 5D        | (x, y, z, w, h)    | 5D space |
| --------- | ------------------ | -------- |
It’s just like:
    1D → 1 axis (a line)
    2D → 2 axes (a plane)
    3D → 3 axes (normal space)
    4D → 4 axes (same idea, just one more)
    5D → 5 axes (same idea, just two more axis from 3d)

1D (one axis):
<----|----|----|---->
    -2    0    2
Point example: x = -2
Needs 1 number → (x)

2D (two axes):
        y
        ↑
   2    |      • (1,2)
        |
--------+--------→ x
       0
Point example: (1, 2)
Needs 2 numbers → (x, y)

3D (three axes):
        z
        ↑
        |
        • (1,2,3)
       /
      /
     y
     →
    x
Point example: (1, 2, 3)
Needs 3 numbers → (x, y, z)

🔹 4D (four axes):
Cannot draw fully, but same logic.
Point example: (1, 2, 3, 4)
Means:
    1 on axis1
    2 on axis2
    3 on axis3
    4 on axis4
    Needs 4 numbers

🔹 5D (four axes):
  same as 4 but only one axis more
  Point example: (1, 2, 3, 4, 5)
  Needs 5 numbers

Summary:
    If a point needs N numbers, it lives in N-dimensional space.

"""


import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2TokenizerFast



# -----------------------------------------------------------------------------
# 2) Causal Self-Attention
# -----------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.block_size = block_size

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(block_size, block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # B,H,T,hd
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # B,H,T,T
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        w = F.softmax(scores, dim=-1)
        w = self.dropout(w)

        out = w @ v  # B,H,T,hd
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # B,T,C
        out = self.proj(out)
        out = self.dropout(out)
        return out


# -----------------------------------------------------------------------------
# 3) MLP / FFN
# -----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, expansion: int = 4):
        super().__init__()
        self.d_model = d_model
        self.d_ff = expansion * d_model
        self.fc1 = nn.Linear(d_model, self.d_ff)     # bias=True # creates W1, b1
        self.fc2 = nn.Linear(self.d_ff, d_model)     # bias=True # creates W2, b2
        self.dropout = nn.Dropout(dropout)
        # W1 = self.fc1.weight  # (16,4)
        # b1 = self.fc1.bias  # (16,)
        # W2 = self.fc2.weight  # (4,16)
        # b2 = self.fc2.bias  # (4,)
        # print(W1, b1, W2, b2)

    def forward(self, x):
        """
            Here is the clean **text equation**:
            ```
            MLP(x) = W2 * σ(W1 * x + b1) + b2
            ```
            Where:
            * `x` = input vector
            * `W1` = first linear layer weight matrix
            * `b1` = first bias
            * `σ` = activation function (e.g., GELU)
            * `W2` = second linear layer weight matrix
            * `b2` = second bias
            If using GELU specifically:
            ```
            MLP(x) = W2 * GELU(W1 * x + b1) + b2
            ```
        """
        print(self.d_model)  # 4
        print(self.d_ff)  # 16
        print(self.fc1)  # Linear(in_features=4, out_features=16, bias=True)
        print(self.fc2)  # Linear(in_features=4, out_features=16, bias=True)

        # three token weight matrix come from attn
        # tensor([[[0.8469, -1.4310, 1.0216, -0.4374],   # t1 -- dim 4
        #          [0.9024, 1.0219, -0.5813, -1.3429],   # t2 -- dim 4
        #          [1.3692, -1.3632, 0.3623, -0.3682]]], # t3 -- dim 4
        #        grad_fn= < NativeLayerNormBackward0 >)
        # print(x)
        x = self.fc1(x)
        # tensor([[[-0.1566, 0.1160, 0.0010, -0.1274, -0.1099, -0.1191, -0.1081,
        #           -0.1062, -0.0563, -0.1332, -0.1696, 0.6289, -0.1489, -0.0363,
        #           -0.1507, 0.8103], # t1
        #          [-0.1171, -0.1672, 0.2513, 0.5569, 0.9776, 0.0880, 0.1600,
        #           -0.1054, 0.2088, -0.1700, 0.2457, 0.1035, -0.1024, 0.3874,
        #           -0.1622, -0.0338], # t2
        #          [-0.1408, 0.0385, 0.0069, -0.1188, -0.0794, -0.1471, 0.0968,
        #           -0.1060, 0.1169, -0.1552, -0.1664, 0.7106, -0.1452, 0.2318,
        #           -0.0893, 0.7469]]], # t3
        #           grad_fn= < GeluBackward0 >)
        print(x)
        x = F.gelu(x)
        # tensor([[[-0.1566, 0.1160, 0.0010, -0.1274, -0.1099, -0.1191, -0.1081,
        #           -0.1062, -0.0563, -0.1332, -0.1696, 0.6289, -0.1489, -0.0363,
        #           -0.1507, 0.8103], # t1
        #          [-0.1171, -0.1672, 0.2513, 0.5569, 0.9776, 0.0880, 0.1600,
        #           -0.1054, 0.2088, -0.1700, 0.2457, 0.1035, -0.1024, 0.3874,
        #           -0.1622, -0.0338], # t2
        #          [-0.1408, 0.0385, 0.0069, -0.1188, -0.0794, -0.1471, 0.0968,
        #           -0.1060, 0.1169, -0.1552, -0.1664, 0.7106, -0.1452, 0.2318,
        #           -0.0893, 0.7469]]], # t3
        #           grad_fn= < GeluBackward0 >)
        print(x)
        x = self.dropout(x)
        x = self.fc2(x)
        # tensor([[[0.0383, 0.0328, -0.1017, -0.1895],
        #          [-0.2515, -0.1808, -0.1593, -0.3654],
        #          [0.2115, 0.0737, -0.0670, -0.2259]]], grad_fn= < ViewBackward0 >)
        print(x)

        x = self.dropout(x)
        return x


# -----------------------------------------------------------------------------
# 4) Transformer Block (Pre-LN)
# -----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# -----------------------------------------------------------------------------
# 5) TinyGPT
# -----------------------------------------------------------------------------
class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, d_model=256, n_heads=8, n_layers=6, dropout=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx, targets=None, return_hidden=False):
        B, T = idx.shape
        if T > self.block_size:
            idx = idx[:, -self.block_size:]
            T = idx.shape[1]

        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        x = self.drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), targets.reshape(-1))

        if return_hidden:
            return logits, loss, x
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=3, temperature=0.8, top_k=2, greedy=False):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond, targets=None)
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            # print(logits)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(logits, dim=-1)
            if greedy:
                next_id = torch.argmax(probs, dim=-1, keepdim=True)
            else:
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
            # print("gen idx: ", idx)
        return idx


# -----------------------------------------------------------------------------
# 6) Helpers
# -----------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

def get_batch(data_ids: torch.Tensor, block_size: int, batch_size: int, device: str):
    max_start = len(data_ids) - block_size - 1
    if max_start <= 1:
        raise ValueError("Dataset too small. Add more text or reduce block_size.")
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data_ids[i:i + block_size] for i in ix])
    y = torch.stack([data_ids[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)

def logprob_of_sequence(model: TinyGPT, idx_full: torch.Tensor):
    # log p(tokens[1:] | tokens[:-1])
    logits, _ = model(idx_full[:, :-1], targets=None)
    logp = F.log_softmax(logits, dim=-1)
    target = idx_full[:, 1:]
    tok_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_logp.sum(dim=-1)  # (B,)

def sample_answer(model: TinyGPT, prompt_ids: torch.Tensor, max_new_tokens=30, temperature=1.0, top_k=20):
    # sampling-based generation (no gradients)
    return model.generate(prompt_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, greedy=False)

# -----------------------------------------------------------------------------
# 8) Main: build data, tokenize, train in 3 phases
# -----------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------
    # Datasets
    # -------------------------
    pretrain_text = ("""
How are you going on brother
""" * 20).strip() + "\n"


    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    data_ids_pre = torch.tensor(tok.encode(pretrain_text), dtype=torch.long)

    print("Device:", device)
    print("Restricted vocab_size:", tok.vocab_size)
    print("Pretrain tokens:", len(data_ids_pre))

    # -------------------------
    # Build model
    # -------------------------
    block_size = 3  # three token work in a single time e.g how, are, you
    d_model = 4
    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        d_model=d_model,
        n_heads=1,
        n_layers=1,
        dropout=0.1,
    ).to(device)

    print(f"Total params: {count_params(model):,} (~{count_params(model)/1e6:.2f}M)")

    # -----------------------------------------------------------------------------
    # 🟢 Phase 1: Pretraining (CrossEntropy next-token)
    # -----------------------------------------------------------------------------
    print("\n" + "=" * 40)
    print("PHASE 1: PRETRAIN (next-token CrossEntropy)")
    print("=" * 40)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    pre_steps = 1
    for step in range(1, pre_steps + 1):
        xb, yb = get_batch(data_ids_pre, block_size=min(block_size, len(data_ids_pre) - 2), batch_size=1, device=device)
        logits, loss = model(xb, yb)  # forward
        opt.zero_grad(set_to_none=True)
        loss.backward()  # gradients for W1,W2,b1,b2,...
        opt.step()      # update to reduce loss

        if step % 1000 == 0:
            print(f"[PRE] step {step}/{pre_steps} loss={loss.item():.4f}")

    #
    # # quick generation check
    # prompt = "How are"
    # idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    # out = model.generate(idx, max_new_tokens=3, temperature=0.8, top_k=2, greedy=False)
    # print("\n[PRE] Sample generation:\n", tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()