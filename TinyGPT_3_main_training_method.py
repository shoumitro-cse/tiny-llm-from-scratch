"""

Yes — broadly speaking, LLMs are typically trained in 3 main stages:

### 1 Pretraining

* Train on massive unlabeled text data
* Objective: predict next token
* Method: self-supervised learning
* Output: a base language model

### 2 Supervised Fine-Tuning (SFT)

* Train on instruction–response pairs
* Humans (or curated datasets) provide good examples
* Teaches the model how to follow instructions

### 3 Alignment (often RLHF)

* Reinforcement Learning from Human Feedback
* Humans rank outputs
* A reward model is trained
* RL optimizes the model toward preferred behavior

RLHF
------------------------
Prompt
   ↓
Policy Model
   ↓
Multiple Answers
   ↓
Human Preference
   ↓
Reward Model
   ↓
Policy Update (RL)
   ↓
Better Model

Reward signal = positive feedback (increase probability)
Penalty signal = negative feedback (decrease probability)
Both are just numbers used in gradient update.

example:
Good answer  →  +2.0 reward  →  push up probability
Bad answer   →  -1.0 reward  →  push down probability

                 ┌────────────────────┐
                 │       Prompt       │
                 └─────────┬──────────┘
                           ↓
                 ┌────────────────────┐
                 │    Policy Model    │
                 └─────────┬──────────┘
                           ↓
              ┌──────────────────────────┐
              │   Generated Answer       │
              └─────────┬────────────────┘
                        ↓
              ┌──────────────────────────┐
              │      Reward Model        │
              └─────────┬────────────────┘
                        ↓
         ┌───────────────────────────────┐
         │         Reward Score R        │
         └─────────┬───────────────┬─────┘
                   │               │
                   │               │
         R > 0     │               │     R < 0
     (Good Answer) │               │ (Bad Answer)
                   │               │
                   ↓               ↓
        Increase probability    Decrease probability
          of this answer          of this answer
                   │               │
                   └───────┬───────┘
                           ↓
                ┌────────────────────┐
                │   Policy Update    │
                │   (Gradient Step)  │
                └─────────┬──────────┘
                           ↓
                ┌────────────────────┐
                │    Better Model    │
                └────────────────────┘

## 🔵 Meaning
Reward  (R > 0)  →  Push model toward this answer
Penalty (R < 0)  →  Push model away from this answer


## 🔴 Mathematical View
Loss = - R * log π(a | s)
If R > 0  →  increase log π(a|s)
If R < 0  →  decrease log π(a|s)



So yes — people often summarize LLM training as:

> Pretraining → SFT → RLHF

Some pipelines may add extra steps (like DPO instead of RLHF), but conceptually it's these three phases.

🟢 Pretraining (raw text → next token)
🔵 SFT (Supervised Fine-tuning) --> (instruction → answer text, still next token)
🔴 Toy RLHF (preferences → reward model → policy gradient) # here RLHF = Reinforcement Learning from Human Feedback

"""
# TinyGPT full demo: Pretraining (next-token) + SFT + Toy RLHF (Reward Model + REINFORCE+KL)
# -----------------------------------------------------------------------------
# Requirements:
#   pip install torch transformers
#
# Notes:
# - This is an EDUCATIONAL toy RLHF loop (REINFORCE-style). Real RLHF uses PPO + better KL control.
# - Restricted vocab is built from all dataset text so tokens are consistent.
# - Tiny dataset => model will mostly "memorize", that's fine for learning.
# -----------------------------------------------------------------------------

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2TokenizerFast


# -----------------------------------------------------------------------------
# 1) Restricted vocab tokenizer (maps GPT-2 base token IDs -> small IDs)
# -----------------------------------------------------------------------------
class RestrictedBPETokenizer:
    def __init__(self, base_tokenizer: GPT2TokenizerFast, allowed_base_ids: list[int]):
        self.base = base_tokenizer
        self.allowed_base_ids = allowed_base_ids
        self.base_to_small = {bid: i for i, bid in enumerate(allowed_base_ids)}
        self.small_to_base = {i: bid for i, bid in enumerate(allowed_base_ids)}
        self.vocab_size = len(allowed_base_ids)

    def encode(self, text: str) -> list[int]:
        base_ids = self.base.encode(text)
        # keep only known ids
        return [self.base_to_small[bid] for bid in base_ids if bid in self.base_to_small]

    def decode(self, small_ids: list[int]) -> str:
        base_ids = [self.small_to_base[i] for i in small_ids]
        return self.base.decode(base_ids, skip_special_tokens=True)

    def decode_token(self, small_id: int) -> str:
        return self.decode([small_id])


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
        d_ff = expansion * d_model
        self.fc1 = nn.Linear(d_model, d_ff)     # bias=True
        self.fc2 = nn.Linear(d_ff, d_model)     # bias=True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)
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
    def generate(self, idx, max_new_tokens=60, temperature=0.8, top_k=30, greedy=False):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond, targets=None)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(logits, dim=-1)
            if greedy:
                next_id = torch.argmax(probs, dim=-1, keepdim=True)
            else:
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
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
# 7) Reward Model (toy)
# -----------------------------------------------------------------------------
class RewardModel(nn.Module):
    """
    Reward = linear head on last-token hidden state.
    r(prompt+answer) = w^T h_last + b
    """
    def __init__(self, base_gpt: TinyGPT, d_model: int):
        super().__init__()
        self.gpt = base_gpt
        self.reward_head = nn.Linear(d_model, 1)

    def forward(self, idx):
        _, _, h = self.gpt(idx, targets=None, return_hidden=True)  # (B,T,d)
        last_h = h[:, -1, :]  # (B,d)
        r = self.reward_head(last_h).squeeze(-1)  # (B,)
        return r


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
Hello world.
I love cats.
The sky is blue.
The sun is bright.
Deep learning uses neural networks.
Transformers use attention.
Write a Python function to add two numbers.
Answer: def add(a,b): return a+b
Write a Python function to reverse a string.
Answer: def rev(s): return s[::-1]
Write a Python function to check prime.
Answer: def is_prime(n):
    if n < 2: return False
    for i in range(2, int(n**0.5)+1):
        if n % i == 0: return False
    return True
""" * 20).strip() + "\n"

    sft_pairs = [
        # Basic
        ("Instruction: Say hi.\nAnswer:", " Hi!\n"),
        ("Instruction: 2+2?\nAnswer:", " 4\n"),
        ("Instruction: Reverse 'abc'.\nAnswer:", " cba\n"),
        ("Instruction: What is Python?\nAnswer:", " Python is a programming language.\n"),

        # Math
        ("Instruction: 5 + 7?\nAnswer:", " 12\n"),
        ("Instruction: 10 - 3?\nAnswer:", " 7\n"),
        ("Instruction: 6 * 4?\nAnswer:", " 24\n"),
        ("Instruction: 8 / 2?\nAnswer:", " 4\n"),

        # Python functions
        ("Instruction: Write Python function to add two numbers.\nAnswer:",
        " def add(a, b):\n    return a + b\n"),
        ("Instruction: Write Python function to subtract two numbers.\nAnswer:",
        " def subtract(a, b):\n    return a - b\n"),
        ("Instruction: Write Python function to multiply two numbers.\nAnswer:",
        " def multiply(a, b):\n    return a * b\n"),
        ("Instruction: Write Python function to reverse a string.\nAnswer:",
        " def reverse_string(s):\n    return s[::-1]\n"),
        ("Instruction: Write Python function to check if number is even.\nAnswer:",
        " def is_even(n):\n    return n % 2 == 0\n"),

        # Simple knowledge
        ("Instruction: What is the capital of France?\nAnswer:", " Paris\n"),
        ("Instruction: What color is the sky?\nAnswer:", " Blue\n"),
        ("Instruction: What do cats say?\nAnswer:", " Meow\n"),
        ("Instruction: What do dogs say?\nAnswer:", " Woof\n"),

        # Tiny explanations
        ("Instruction: What is AI?\nAnswer:",
        " AI stands for Artificial Intelligence.\n"),
        ("Instruction: What is machine learning?\nAnswer:",
        " Machine learning is a method of training models using data.\n"),
        ("Instruction: What is a variable in Python?\nAnswer:",
        " A variable stores a value in Python.\n"),

        # String operations
        ("Instruction: Uppercase 'hello'.\nAnswer:", " HELLO\n"),
        ("Instruction: Lowercase 'WORLD'.\nAnswer:", " world\n"),
        ("Instruction: Length of 'cat'?\nAnswer:", " 3\n"),

        # Logical
        ("Instruction: Is 10 greater than 5?\nAnswer:", " Yes\n"),
        ("Instruction: Is 3 greater than 9?\nAnswer:", " No\n"),
    ]
    sft_text = ""
    for instr, ans in sft_pairs:
        sft_text += instr + ans + "\n"

    prefs = [
        # Math
        {"prompt": "Instruction: 2+2?\nAnswer:", "chosen": " 4\n", "rejected": " 5\n"},
        {"prompt": "Instruction: 5+7?\nAnswer:", "chosen": " 12\n", "rejected": " 13\n"},
        {"prompt": "Instruction: 10-3?\nAnswer:", "chosen": " 7\n", "rejected": " 6\n"},
        {"prompt": "Instruction: 6*4?\nAnswer:", "chosen": " 24\n", "rejected": " 20\n"},
        {"prompt": "Instruction: 8/2?\nAnswer:", "chosen": " 4\n", "rejected": " 2\n"},

        # Greetings
        {"prompt": "Instruction: Say hi.\nAnswer:", "chosen": " Hi!\n", "rejected": " Bye.\n"},
        {"prompt": "Instruction: Greet the user politely.\nAnswer:",
        "chosen": " Hello! Nice to meet you.\n",
        "rejected": " What?\n"},

        # Reverse string
        {"prompt": "Instruction: Reverse 'abc'.\nAnswer:", "chosen": " cba\n", "rejected": " abc\n"},
        {"prompt": "Instruction: Reverse 'dog'.\nAnswer:", "chosen": " god\n", "rejected": " dog\n"},

        # Python code quality
        {"prompt": "Instruction: Write Python function to add two numbers.\nAnswer:",
        "chosen": " def add(a, b):\n    return a + b\n",
        "rejected": " add numbers\n"},

        {"prompt": "Instruction: Write Python function to reverse string.\nAnswer:",
        "chosen": " def reverse_string(s):\n    return s[::-1]\n",
        "rejected": " return string\n"},

        # Knowledge
        {"prompt": "Instruction: What is the capital of France?\nAnswer:",
        "chosen": " Paris\n",
        "rejected": " London\n"},

        {"prompt": "Instruction: What color is the sky?\nAnswer:",
        "chosen": " Blue\n",
        "rejected": " Green\n"},

        # Logical correctness
        {"prompt": "Instruction: Is 10 greater than 5?\nAnswer:",
        "chosen": " Yes\n",
        "rejected": " No\n"},

        {"prompt": "Instruction: Is 3 greater than 9?\nAnswer:",
        "chosen": " No\n",
        "rejected": " Yes\n"},
    ]

    # -------------------------
    # Build restricted vocab from ALL text used
    # -------------------------
    base = GPT2TokenizerFast.from_pretrained("gpt2")
    all_text = pretrain_text + "\n" + sft_text + "\n"
    for ex in prefs:
        all_text += ex["prompt"] + ex["chosen"] + ex["rejected"] + "\n"

    base_ids = base.encode(all_text)
    allowed_base_ids = sorted(set(base_ids))
    tok = RestrictedBPETokenizer(base, allowed_base_ids)

    data_ids_pre = torch.tensor(tok.encode(pretrain_text), dtype=torch.long)
    data_ids_sft = torch.tensor(tok.encode(sft_text), dtype=torch.long)

    print("Device:", device)
    print("Restricted vocab_size:", tok.vocab_size)
    print("Pretrain tokens:", len(data_ids_pre))
    print("SFT tokens:", len(data_ids_sft))

    # -------------------------
    # Build model
    # -------------------------
    block_size = 128
    d_model = 256
    model = TinyGPT(
        vocab_size=tok.vocab_size,
        block_size=block_size,
        d_model=d_model,
        n_heads=8,
        n_layers=6,
        dropout=0.1,
    ).to(device)

    print(f"Total params: {count_params(model):,} (~{count_params(model)/1e6:.2f}M)")

    # -----------------------------------------------------------------------------
    # 🟢 Phase 1: Pretraining (CrossEntropy next-token)
    # -----------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 1: PRETRAIN (next-token CrossEntropy)")
    print("=" * 80)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    pre_steps = 300
    for step in range(1, pre_steps + 1):
        xb, yb = get_batch(data_ids_pre, block_size=min(block_size, len(data_ids_pre) - 2), batch_size=16, device=device)
        _, loss = model(xb, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"[PRE] step {step}/{pre_steps} loss={loss.item():.4f}")

    # quick generation check
    prompt = "Write a Python function to add two numbers.\nAnswer:"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=60, temperature=0.8, top_k=20, greedy=False)
    print("\n[PRE] Sample generation:\n", tok.decode(out[0].tolist()))

    # -----------------------------------------------------------------------------
    # 🔵 Phase 2: SFT (still CrossEntropy, but instruction-format)
    # -----------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 2: SFT (instruction -> answer, still CrossEntropy)")
    print("=" * 80)

    model.train()
    sft_steps = 300
    for step in range(1, sft_steps + 1):
        xb, yb = get_batch(data_ids_sft, block_size=min(block_size, len(data_ids_sft) - 2), batch_size=16, device=device)
        _, loss = model(xb, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"[SFT] step {step}/{sft_steps} loss={loss.item():.4f}")

    # generation after SFT
    prompt = "Instruction: Reverse 'abc'.\nAnswer:"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=30, temperature=0.7, top_k=20, greedy=True)
    print("\n[SFT] Sample generation:\n", tok.decode(out[0].tolist()))

    # -----------------------------------------------------------------------------
    # 🔴 Phase 3: Toy RLHF
    #   Step A: Train Reward Model on (chosen vs rejected)
    #   Step B: Policy update with REINFORCE-style loss + KL to reference model
    # -----------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PHASE 3: TOY RLHF (Reward Model + REINFORCE + KL)")
    print("=" * 80)

    # Reference policy (frozen): stays close via KL-like penalty
    ref_model = copy.deepcopy(model).eval().to(device)
    for p in ref_model.parameters():
        p.requires_grad = False

    # Reward model starts from a copy (toy)
    rm_base = copy.deepcopy(model).to(device)
    rm = RewardModel(rm_base, d_model=d_model).to(device)
    rm_opt = torch.optim.AdamW(rm.parameters(), lr=1e-4)

    def encode_prompt_answer(prompt_text: str, answer_text: str):
        ids = tok.encode(prompt_text + answer_text)
        return torch.tensor([ids], dtype=torch.long, device=device)

    # --- Step A: Train reward model ---
    rm.train()
    rm_steps = 300
    for step in range(1, rm_steps + 1):
        ex = prefs[(step - 1) % len(prefs)]
        chosen_ids = encode_prompt_answer(ex["prompt"], ex["chosen"])
        rejected_ids = encode_prompt_answer(ex["prompt"], ex["rejected"])

        r_ch = rm(chosen_ids)     # (1,)
        r_rj = rm(rejected_ids)   # (1,)

        # Bradley-Terry / pairwise preference loss:
        # L = -log(sigmoid(r_chosen - r_rejected))
        loss = -F.logsigmoid(r_ch - r_rj).mean()

        rm_opt.zero_grad(set_to_none=True)
        loss.backward()
        rm_opt.step()

        if step % 100 == 0:
            print(f"[RM] step {step}/{rm_steps} loss={loss.item():.4f} r_ch={r_ch.item():.3f} r_rj={r_rj.item():.3f}")

    rm.eval()

    # --- Step B: Policy improvement (toy) ---
    # Loss:  L = -(reward * logp_cur - beta * (logp_cur - logp_ref))
    # Here (logp_cur - logp_ref) is a crude KL-ish penalty.
    beta_kl = 0.02
    rl_opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()

    def rollout_and_update(prompt_text: str, max_new_tokens=20):
        prompt_ids = torch.tensor([tok.encode(prompt_text)], dtype=torch.long, device=device)

        # sample from current policy
        full_ids = sample_answer(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0, top_k=20)

        # reward from RM (no grad)
        with torch.no_grad():
            reward = rm(full_ids).item()

        # logprob under current policy (with grad)
        logp_cur = logprob_of_sequence(model, full_ids)  # (1,)

        # logprob under ref policy (no grad)
        with torch.no_grad():
            logp_ref = logprob_of_sequence(ref_model, full_ids)  # (1,)

        kl_approx = (logp_cur - logp_ref)  # (1,)
        loss = -(reward * logp_cur - beta_kl * kl_approx).mean()

        rl_opt.zero_grad(set_to_none=True)
        loss.backward()
        rl_opt.step()

        return reward, float(loss.item()), tok.decode(full_ids[0].tolist())

    rlhf_steps = 60
    for step in range(1, rlhf_steps + 1):
        ex = prefs[(step - 1) % len(prefs)]
        reward, loss_val, text_out = rollout_and_update(ex["prompt"], max_new_tokens=20)

        if step % 10 == 0:
            print(f"[RLHF] step {step}/{rlhf_steps} reward={reward:.3f} loss={loss_val:.4f}")
            print(text_out)
            print("-" * 60)

    # Final generation check
    prompt = "Instruction: 2+2?\nAnswer:"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=20, temperature=0.7, top_k=20, greedy=True)
    print("\n[FINAL] Generation after Toy RLHF:\n", tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()