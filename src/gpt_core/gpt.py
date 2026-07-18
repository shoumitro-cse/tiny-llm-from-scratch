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

🟢 Self-Supervised Learning (Pretraining) --> (raw text → next token)
🔵 Supervised Learning (SFT = Supervised Fine-tuning) --> (instruction → answer text, still next token)
🔴 Reinforcement Learning -->  RLHF (preferences → reward model → policy gradient) # here RLHF = Reinforcement Learning from Human Feedback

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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from gpt_core.base_tokenizer import BaseTokenizer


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
        """
        Causal Self-Attention (Multi-Head) — step-by-step docs (matches the exact code)
        This forward() takes input token vectors and mixes information across tokens
        (using attention), while enforcing causality (no looking at future tokens).
        ------------------------------------------------------------
        Input / Shapes
        x.shape = (B, T, C)
        Where:
            B = batch size (number of sequences processed in parallel)
            T = sequence length (number of tokens)
            C = d_model (hidden size, e.g. 256)
        Example:
            B=1, T=3, C=256
            x = [token_0_vector, token_1_vector, token_2_vector]

        Each token vector is length C.
        ------------------------------------------------------------
        Step 1) Create Q, K, V with one linear layer
        qkv = self.qkv(x)
        self.qkv is Linear(C -> 3C), so:
            qkv.shape = (B, T, 3C)
        Then split into three parts:
            q, k, v = qkv.chunk(3, dim=-1)
        So:
            q.shape = (B, T, C)
            k.shape = (B, T, C)
            v.shape = (B, T, C)
        Meaning:
            Q (Query)  = "What am I looking for?"
            K (Key)    = "What do I contain?"
            V (Value)  = "What information do I provide?"
        ------------------------------------------------------------
        Step 2) Split into multiple heads
        We use n_heads heads to allow multiple "views" of attention.
        head_dim = C / n_heads  (must divide evenly)
        Reshape each of q,k,v:
            q = q.view(B, T, n_heads, head_dim).transpose(1, 2)
            k = k.view(B, T, n_heads, head_dim).transpose(1, 2)
            v = v.view(B, T, n_heads, head_dim).transpose(1, 2)
        After this:
            q.shape = (B, H, T, hd)
            k.shape = (B, H, T, hd)
            v.shape = (B, H, T, hd)
        Where:
            H  = n_heads
            hd = head_dim
        Example (C=256, H=8):
            hd = 32
            q,k,v shapes become (B, 8, T, 32)
        IMPORTANT:
            Each head attends independently (no mixing between heads at this point).
        ------------------------------------------------------------
        Step 3) Attention scores = Q @ K^T
        scores = (q @ k.transpose(-2, -1)) / sqrt(head_dim)
        k.transpose(-2, -1) changes (B,H,T,hd) -> (B,H,hd,T)
        Matrix multiplication:
            (B,H,T,hd) @ (B,H,hd,T) -> (B,H,T,T)
        So:
            scores.shape = (B, H, T, T)
        Meaning:
            scores[b, h, i, j] = how much token i (as query) should attend to token j (as key)
            for batch b and head h.
        Interpretation:
            For each head, you get a T×T matrix.
            Each row i is "where token i looks".
        Scaling by 1/sqrt(head_dim) prevents dot-products from getting too large
        and stabilizes softmax.
        ------------------------------------------------------------
        Step 4) Apply causal mask (no future tokens)
        scores = scores.masked_fill(self.causal_mask[:, :, :T, :T] == 0, -inf)
        self.causal_mask is lower-triangular, so it allows only j <= i.
        Effect:
            Token i can attend to:
                tokens 0..i
            Token i cannot attend to:
                tokens i+1..T-1  (future)
        Example T=4 mask (allowed positions):
            i=0: [1, 0, 0, 0]
            i=1: [1, 1, 0, 0]
            i=2: [1, 1, 1, 0]
            i=3: [1, 1, 1, 1]
        Masked positions become -inf, and softmax(-inf) becomes 0 probability.
        ------------------------------------------------------------
        Step 5) Convert scores → attention weights
        w = softmax(scores, dim=-1)
        Shape:
            w.shape = (B, H, T, T)
        Now each row sums to 1:
            sum_j w[b,h,i,j] = 1
        Meaning:
            w[b,h,i,:] is the probability distribution of which past tokens i attends to.
        Then:
            w = dropout(w)
        Dropout randomly removes some attention links during training.
        ------------------------------------------------------------
        Step 6) Weighted sum of values
        out = w @ v
        Shapes:
            w:   (B, H, T, T)
            v:   (B, H, T, hd)
        Matrix multiply:
            (B,H,T,T) @ (B,H,T,hd) -> (B,H,T,hd)
        So:
            out.shape = (B, H, T, hd)
        Meaning:
            out[b,h,i,:] = sum_j w[b,h,i,j] * v[b,h,j,:]
            Token i becomes a mixture of value vectors from allowed tokens.
        This is where "context mixing" happens.
        ------------------------------------------------------------
        Step 7) Merge heads back to (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        Before merge:
            out.shape = (B, H, T, hd)
        After transpose:
            (B, T, H, hd)
        Then reshape:
            (B, T, H*hd) = (B, T, C)
        So we combine all heads into one C-dimensional vector per token.
        ------------------------------------------------------------
        Step 8) Output projection
        out = self.proj(out)
        self.proj is Linear(C -> C), so shape stays:
            out.shape = (B, T, C)
        This mixes information across heads and produces the final attention output.
        Then dropout again:
            out = dropout(out)
        ------------------------------------------------------------
        Summary (One line)
        Attention(x) does:
            Q,K,V = Linear(x)
            scores = (Q K^T)/sqrt(dk) + causal_mask
            weights = softmax(scores)
            context = weights V
            output = Linear(context)
        Shapes:
            x:       (B, T, C)
            scores:  (B, H, T, T)
            weights: (B, H, T, T)
            out:     (B, T, C)
        Result:
            Each token output vector now contains information from previous tokens
            (but never future tokens because of the causal mask).
        """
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
        """
        MLP / FeedForward Network (FFN) — step-by-step docs (matches the exact code)
        This MLP is the "token-wise thinking" part of a Transformer block.
        Key idea:
            - Attention mixes information ACROSS tokens (context mixing).
            - MLP transforms information WITHIN each token vector (no token mixing).
        So the MLP is applied independently to every token position.
        ------------------------------------------------------------
        Input / Shapes
        x.shape = (B, T, C)
        Where:
            B = batch size
            T = number of tokens (sequence length)
            C = d_model (hidden size, e.g., 256)
        Each token is a vector of length C.
        Example:
            B=1, T=3, C=256
            x contains 3 token vectors, each 256 numbers.
        ------------------------------------------------------------
        MLP Architecture
        We use an "expand then compress" structure:
            fc1: C -> d_ff
            GELU nonlinearity
            dropout
            fc2: d_ff -> C
            dropout
        Where:
            d_ff = expansion * C
        Typical expansion = 4
        So if C=256:
            d_ff = 1024
        So per token:
            256 -> 1024 -> 256
        ------------------------------------------------------------
        Step 1) First Linear Layer (Expansion)
        x = self.fc1(x)
        Shapes:
            fc1.weight shape = (d_ff, C)
            fc1.bias   shape = (d_ff,)
        Input:
            x.shape = (B, T, C)
        Output:
            x.shape = (B, T, d_ff)
        Meaning:
            Each token vector grows from C features to d_ff features.
            This gives the network more capacity to form richer feature combinations.
        Mathematically (per token vector):
            h = x @ W1^T + b1
        ------------------------------------------------------------
        Step 2) Nonlinearity (GELU)
        x = F.gelu(x)
        Shape stays:
            (B, T, d_ff)
        Why GELU matters:
            Without a nonlinearity, two linear layers collapse into one linear layer.
            GELU allows the model to represent complex nonlinear patterns.
        ------------------------------------------------------------
        Step 3) Dropout (regularization)
        x = self.dropout(x)
        Shape unchanged:
            (B, T, d_ff)
        Dropout behavior:
            - training: randomly zeroes some activations to reduce overfitting
            - eval/inference: does nothing
        ------------------------------------------------------------
        Step 4) Second Linear Layer (Compression back to C)
        x = self.fc2(x)
        Shapes:
            fc2.weight shape = (C, d_ff)
            fc2.bias   shape = (C,)
        Input:
            (B, T, d_ff)
        Output:
            (B, T, C)
        Mathematically (per token vector):
            y = h @ W2^T + b2
        This returns each token back to the original model width C.
        ------------------------------------------------------------
        Step 5) Final Dropout
        x = self.dropout(x)
        Final output shape:
            (B, T, C)
        ------------------------------------------------------------
        Important Notes
        1) No token mixing:
            The MLP is applied independently for each token position.
            Token i does NOT directly use token j inside the MLP.
            (Token mixing already happened in attention.)
        2) What the MLP learns:
            The MLP learns feature transformations like:
                - pattern detectors
                - nonlinear combinations
                - syntax/semantic feature shaping
                - rewriting internal representations
        3) One-line formula:
            MLP(x) = Dropout( (GELU(x W1 + b1)) W2 + b2 )
        (Linear layer shapes written in math form:
            W1: (C, d_ff), W2: (d_ff, C)
        PyTorch stores them transposed internally.)
        ------------------------------------------------------------
        Summary
        Input:
            (B, T, C)
        Process:
            expand features -> nonlinear transform -> compress back
        Output:
            (B, T, C)
        So the MLP is a per-token nonlinear transformation that increases model capacity.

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

        # MLP(x) = W2 * GELU(W1 * x + b1) + b2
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
    """
    TinyGPT is a small GPT-style decoder-only Transformer for next-token prediction.
    It supports:
        - Training (forward with targets -> cross-entropy loss)
        - Inference / generation (autoregressive next-token sampling)
        - Optional access to final hidden states (return_hidden=True)
    ------------------------------------------------------------
    1) What TinyGPT Learns (Core Task)
    TinyGPT is trained to predict the NEXT token.
    Given a sequence of token IDs:
        [t0, t1, t2, t3, ...]
    The model learns:
        P(t1 | t0)
        P(t2 | t0, t1)
        P(t3 | t0, t1, t2)
        ...
    So training objective is "next-token cross entropy".
    ------------------------------------------------------------
    2) Main Components (Architecture)
    TinyGPT has these major parts:
    A) Embeddings
        1) Token embedding: maps token ID -> vector of size d_model
           tok_emb: (vocab_size, d_model)
        2) Position embedding: maps position index -> vector of size d_model
           pos_emb: (block_size, d_model)
        Each input token vector is:
            tok_emb(token_id) + pos_emb(position)
    B) Transformer blocks (repeated n_layers times)
        Each Block is Pre-LN with residuals:
            x = x + Attention(LN1(x))
            x = x + MLP(LN2(x))
        - Attention: mixes information across tokens (context mixing)
                    uses a causal mask so token t cannot see future tokens > t.
        - MLP: transforms each token vector independently (no token mixing)
    C) Final normalization
        ln_f: LayerNorm(d_model)
    D) Output head (language modeling head)
        head: Linear(d_model -> vocab_size)
        produces logits over vocabulary for every token position.
    ------------------------------------------------------------
    3) Important Shapes
    Let:
        B = batch size
        T = sequence length (# tokens)
        C = d_model (hidden size, e.g., 256)
        V = vocab_size (e.g., 50257 for tiktoken "gpt2")
    Then:
        idx shape = (B, T)
    Hidden states:
        x shape = (B, T, C)
    Logits:
        logits shape = (B, T, V)
    During generation (next token only):
        next_logits shape = (B, V)
    ------------------------------------------------------------
    4) Forward Pass Workflow (Training + Inference)
    Method:
        forward(self, idx, targets=None, return_hidden=False)
    Workflow:
    Step 1: Crop context to block_size
        if T > block_size:
            keep only last block_size tokens
        Reason: position embeddings + attention mask are sized for block_size.
    Step 2: Build embeddings
        pos = [0..T-1]
        x = tok_emb(idx) + pos_emb(pos)
    Step 3: Apply dropout
        x = dropout(x)
    Step 4: Pass through Transformer blocks
        for each block:
            x = x + Attention(LN(x))
            x = x + MLP(LN(x))
    Step 5: Final LayerNorm
        x = ln_f(x)
    Step 6: Vocabulary projection (LM head)
        logits = head(x)
        logits = scores for every vocab token at every position
    Step 7 (optional): loss for training
        if targets is provided:
            loss = cross_entropy(logits, targets)
    Returns:
        - logits (B,T,V)
        - loss (scalar or None)
        - if return_hidden=True also returns x (B,T,C)
    ------------------------------------------------------------
    5) How One Next Token is Predicted (Key Idea)
    For an input context:
        idx = [t0, t1, ..., t_{T-1}]
    The model outputs:
        logits for every position (B,T,V)
    To pick the next token after the full context, we use ONLY the last position:
        next_logits = logits[:, -1, :]     # shape (B,V)
    Meaning:
        next_logits gives a score for every token in vocabulary as the next token.
    Convert to probabilities:
        probs = softmax(next_logits)
    Then choose next token:
        - greedy: argmax(probs)
        - sampling: multinomial(probs)
    ------------------------------------------------------------
    6) Generation Workflow (Autoregressive)
    Method:
        generate(self, idx, max_new_tokens, temperature, top_k, greedy)
    Mental steps repeated for each new token:
    FOR step = 1..max_new_tokens:
        1) Crop context
            idx_cond = idx[:, -block_size:]
        2) Forward pass
            logits_all = model(idx_cond)           # (B, T_cond, V)
        3) Take last position only
            next_logits = logits_all[:, -1, :]     # (B, V)
        4) Temperature
            next_logits /= temperature
        5) Top-k (optional)
            keep only top_k logits, set rest to -inf
        6) Softmax -> probabilities
            probs = softmax(next_logits)
        7) Select token
            greedy: next_id = argmax(probs)
            sample: next_id = multinomial(probs)
        8) Append to sequence
            idx = concat(idx, next_id)
    Return:
        idx contains original prompt + generated tokens
    ------------------------------------------------------------
    7) Why "Attention + MLP" Works (Mental Model)
    A Transformer block does two different jobs:
    A) Attention = Communication (token mixing)
        Each token decides "which previous tokens matter" and pulls information
        from them. This is how context flows across the sequence.
    B) MLP = Thinking (feature transformation)
        Each token vector is processed independently through a nonlinear network
        (expand -> GELU -> compress). This changes the internal representation
        of that token (patterns/features), but does not mix tokens.
    So the repeated recipe is:
        Mix tokens (Attention) -> Transform features (MLP)
    ------------------------------------------------------------
    8) Super Short “One-Sentence” Summary
    TinyGPT generates text by repeatedly:
        "Use causal attention to build a context-aware hidden vector for the last token,
         project it into vocab scores, softmax into probabilities, pick one token, append it,
         and repeat."
    ------------------------------------------------------------
    9) Ultra Compact Math View
    Embeddings:
        x0 = TokEmb(idx) + PosEmb(pos)
    For each block l:
        x = x + Attn(LN(x))
        x = x + MLP(LN(x))
    Final:
        x = LN_f(x)
        logits = x @ W_vocab
        loss = CE(logits, targets)   (training)
    Generation:
        next_token ~ softmax(logits_last / temperature)  (optionally top-k filtered)
    ------------------------------------------------------------
    10) Practical Notes / Gotchas
    - vocab_size must match the tokenizer vocabulary used for encoding/decoding.
    - block_size limits maximum context the model can attend to.
    - During training, targets are usually idx shifted by 1 token.
    - Inference uses model.eval() and torch.no_grad() to disable gradients.
    - top_k prevents low-prob tokens from ever being sampled (prob=0 after masking).
    - temperature controls randomness by scaling logits before softmax.

    LLaMA 7B:
    -----------------
    d_model = 4096
    n_layers = 32
    ~7B parameters

    On a MacBook Pro M3, here are **safe,
    ### ✅ Recommended (good balance)
    ```python
    block_size = 512
    d_model    = 768
    n_heads    = 12
    n_layers   = 12
    dropout    = 0.1
    batch_size = 4
    ```
    ### ✅ Smaller / faster
    ```python
    block_size = 512
    d_model    = 512
    n_heads    = 8
    n_layers   = 10
    dropout    = 0.1
    batch_size = 8
    ```
    ### ✅ Bigger (try if you have lots of unified memory; may be slow/oom)
    ```python
    block_size = 512
    d_model    = 1024
    n_heads    = 16
    n_layers   = 16
    dropout    = 0.1
    batch_size = 8

    ### ✅ Tiny
    ```python
    block_size = 128
    d_model    = 256
    n_heads    = 8
    n_layers   = 6
    dropout    = 0.1
    batch_size = 16
    ```
    caffeinate -s python train.py > out.log 2>&1

    Last config
    ---------------------------
    block_size=512,  # 128
    d_model=1024,  # 256
    n_heads=16,  # 8
    n_layers=16,  # 6
    dropout=0.1,
    batch_size=8,

    """

    def __init__(
            self,
            vocab_size: int,
            block_size=256,  # 128
            d_model=512,  # 256
            n_heads=8,  # 8
            n_layers=8,  # 6
            dropout=0.1,
            batch_size=64,  # 16, 32, 48, 64
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.batch_size = batch_size
        self.dropout = dropout
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def get_batch(self, data_ids: torch.Tensor, device: str):
        """
        Suppose you have only 3 sentences:
        I like cats.
        You like dogs.
        We like animals.

        After tokenization, maybe that becomes:
        [101, 55, 88, 9, 202, 55, 77, 9, 303, 55, 999, 9]

        Now if:
        block_size = 4
        batch_size = 3

        samples become:
        x1 = [101, 55, 88, 9]
        y1 = [55, 88, 9, 202]

        x2 = [55, 88, 9, 202]
        y2 = [88, 9, 202, 55]

        x3 = [88, 9, 202, 55]
        y3 = [9, 202, 55, 77]

        What batch_size = 3 means
        It means one training step can take 3 such samples together.
        So one batch could be:

        xb = [
          [101, 55, 88, 9],
          [55, 88, 9, 202],
          [88, 9, 202, 55]
        ]

        yb = [
          [55, 88, 9, 202],
          [88, 9, 202, 55],
          [9, 202, 55, 77]
        ]
        So the shapes would be:

        xb.shape = [3, 4]
        yb.shape = [3, 4]

        Notice:
        it does not care where a sentence starts or ends
        it just slides over tokens
        So for your “150 sentence” question

        If you have 150 sentences, the flow is:
         - all 150 sentences are tokenized
         - all tokens are joined into one long token stream
         - block_size decides how many tokens go into one sample
         - batch_size decides how many samples go into one training step

        """
        max_start = len(data_ids) - self.block_size - 1
        if max_start <= 1:
            raise ValueError("Dataset too small. Add more text or reduce block_size.")
        ix = torch.randint(0, max_start, (self.batch_size,))
        x = torch.stack([data_ids[i:i + self.block_size] for i in ix])
        y = torch.stack([data_ids[i + 1:i + self.block_size + 1] for i in ix])
        return x.to(device), y.to(device)

    def forward(self, idx, targets=None, return_hidden=False):
        """
        TinyGPT.forward(idx, targets=None, return_hidden=False) — step-by-step docs
        (matches the exact code)
        This forward pass does NEXT-TOKEN prediction.
        Given input token IDs (idx), it outputs:
            - logits: scores for every vocab token at every position
            - loss (optional): cross-entropy if targets are provided
            - hidden states (optional): final hidden vectors if return_hidden=True
        ------------------------------------------------------------
        Inputs
        idx: LongTensor of shape (B, T)
            B = batch size (# sequences)
            T = sequence length (# tokens in each sequence)
            Each element is an integer token id in [0, vocab_size-1]
        targets (optional): LongTensor of shape (B, T)
            The "next token" labels (usually idx shifted by 1).
            If provided, we compute cross-entropy loss.
        return_hidden (bool):
            If True, also return the final hidden state x (B, T, d_model)
        ------------------------------------------------------------
        Step 1) Read batch and sequence length
            B, T = idx.shape
        Example:
            idx might be:
                [[12, 25, 7, 90],
                 [ 3,  4, 5,  6]]
            B=2, T=4
        ------------------------------------------------------------
        Step 2) Crop to context window (block_size)
        If sequence is longer than block_size, keep only the last block_size tokens:
            if T > block_size:
                idx = idx[:, -block_size:]
                T = idx.shape[1]
        Why:
            The model was built with position embeddings of length block_size
            and attention mask size block_size, so it cannot safely process
            more than block_size tokens.
        Shape after crop:
            idx.shape = (B, T_cond)
            where T_cond = min(original T, block_size)
        ------------------------------------------------------------
        Step 3) Build positional indices
            pos = torch.arange(T, device=idx.device)
        pos shape:
            (T,)
        Example:
            if T=4:
                pos = [0, 1, 2, 3]
        ------------------------------------------------------------
        Step 4) Token Embedding + Position Embedding
        Token embedding:
            self.tok_emb(idx) produces vectors for each token id.
        Position embedding:
            self.pos_emb(pos) produces vectors for each position index.
        Code:
            x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        Shapes:
            tok_emb(idx).shape = (B, T, d_model)
            pos_emb(pos).shape = (T, d_model)
            pos_emb(pos)[None,:,:].shape = (1, T, d_model)
        Broadcast add gives:
            x.shape = (B, T, d_model)
        Meaning:
            Each token vector includes:
                - what the token is (token embedding)
                - where it is in the sequence (position embedding)
        ------------------------------------------------------------
        Step 5) Dropout on embeddings
            x = self.drop(x)
        Shape unchanged:
            (B, T, d_model)
        Dropout is active only during training.
        ------------------------------------------------------------
        Step 6) Pass through N Transformer Blocks
            for blk in self.blocks:
                x = blk(x)
        Each block keeps shape:
            (B, T, d_model)
        Inside each block:
            - LayerNorm + causal self-attention (mixes previous tokens)
            - LayerNorm + MLP (token-wise nonlinear transform)
            - Residual connections
        After n_layers blocks:
            x is a contextual representation for every token.
        Interpretation:
            x[:, t, :] is the final hidden vector for token position t,
            containing information about tokens 0..t (because causal attention).
        ------------------------------------------------------------
        Step 7) Final LayerNorm
            x = self.ln_f(x)
        Shape stays:
            (B, T, d_model)
        This stabilizes the output before projecting to vocab logits.
        ------------------------------------------------------------
        Step 8) Vocabulary projection (the "LM head")
            logits = self.head(x)
        self.head is Linear(d_model -> vocab_size, bias=False)
        Shapes:
            x.shape      = (B, T, d_model)
            logits.shape = (B, T, vocab_size)
        Meaning:
            logits[b, t, i] = score (raw logit) for vocab token i
                              as the NEXT token after position t.
        Example:
            logits[:, -1, :] is the distribution used to predict the next token
            during generation.
        ------------------------------------------------------------
        Step 9) Loss computation (optional)
        If targets are provided:
            loss = cross_entropy(logits.reshape(-1, vocab_size),
                                 targets.reshape(-1))
        Why reshape:
            CrossEntropy expects (N, vocab_size) for logits and (N,) for targets.
            Here:
                N = B * T
        Meaning:
            This computes average negative log-likelihood of the correct next token
            at every position.
        Typical training setup:
            idx     = tokens[:, 0:T]
            targets = tokens[:, 1:T+1]   (shifted by 1)
        So the model learns:
            predict token(t+1) from tokens(0..t)
        ------------------------------------------------------------
        Step 10) Return values
        If return_hidden=True:
            return logits, loss, x
        Where:
            logits: (B, T, vocab_size)
            loss:   scalar or None
            x:      (B, T, d_model)  final hidden states after ln_f
        Else:
            return logits, loss
        ------------------------------------------------------------
        Summary (One line)
        TinyGPT.forward does:
            x = TokEmb(idx) + PosEmb(pos)
            x = Dropout(x)
            x = Block_1(...Block_N(x)...)
            x = LN_f(x)
            logits = x @ W_vocab
            loss = CE(logits, targets)  (optional)
        Shapes:
            idx:    (B, T)
            logits: (B, T, V)
            hidden: (B, T, d_model)
        """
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
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1),
                ignore_index=-100,
            )

        if return_hidden:
            return logits, loss, x
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=60, temperature=0.7, top_k=30, greedy=False):
        """
        Small Example: Next-Token Prediction + Top-k Sampling
        Assume:
            Vocab tokens = [A, B, C, D, E]
            Vocab size V = 5 --> (e.g., 50257 for tiktoken "gpt2")
            Input tokens = [B, C, A]
            Sequence length T = 3
            Batch size B = 1
        ------------------------------------------------------------
        1) Forward Pass Output
        When we pass the input [B, C, A] to the model:
            logits.shape = (B, T, V) = (1, 3, 5)
        This means:
            For every input position, the model predicts the next token.
        Specifically:
            logits[0, 0, :] → prediction after token B
            logits[0, 1, :] → prediction after token C
            logits[0, 2, :] → prediction after token A (this is the next new token)
        So we get 3 probability distributions (one per position).
        Note:
        Forward Pass — What the Transformer Actually Does
        When we pass input [B, C, A] into the model:
        logits.shape = (B, T, V) = (1, 3, 5)
        But internally, something important happens first:
        The transformer processes ALL tokens together using self-attention.
        Each token is converted into a hidden vector of size d_model.
        For example, if d_model = 256:
            B → h_B  (256 numbers)
            C → h_C  (256 numbers)
            A → h_A  (256 numbers)
        These are called hidden states.
        IMPORTANT:
            The last hidden state (for token A) now contains information
            about B, C, and A — because self-attention allows each token
            to "look at" previous tokens.
        So even though we only use the last position for prediction,
        that position already summarizes the full context.
        ------------------------------------------------------------
        2) Generation Step (Next Token Only)
        During generation, we only care about the last position:
            next_logits = logits[:, -1, :]    # shape (1, 5)
        This represents the scores for:
            [score(A), score(B), score(C), score(D), score(E)]
        These are raw logits (not probabilities).
        Convert to probabilities:
            probs = softmax(next_logits)
        Now:
            probs.shape = (1, 5)
            probs = [P(A), P(B), P(C), P(D), P(E)]
            Sum of probabilities = 1
        ------------------------------------------------------------
        3) Example Numeric Logits
        Suppose:
            next_logits = [2.0, 1.0, 0.5, -1.0, -2.0]
        These correspond to:
            A → 2.0
            B → 1.0
            C → 0.5
            D → -1.0
            E → -2.0
        ------------------------------------------------------------
        4) Top-k Masking (k = 3)
        We keep only the top 3 logits and set the rest to -inf.
        Top 3 values:
            2.0 (A)
            1.0 (B)
            0.5 (C)
        Threshold = 0.5 (3rd largest value)
        Mask everything < 0.5:
            masked_logits = [2.0, 1.0, 0.5, -inf, -inf]
        Now only A, B, C remain possible.
        ------------------------------------------------------------
        5) Softmax After Masking
        Softmax on:
            [2.0, 1.0, 0.5, -inf, -inf]
        Compute exponentials:
            exp(2.0) = 7.389
            exp(1.0) = 2.718
            exp(0.5) = 1.649
            exp(-inf) = 0
            exp(-inf) = 0
        Sum = 7.389 + 2.718 + 1.649 = 11.756
        Final probabilities:
            P(A) = 7.389 / 11.756 ≈ 0.629
            P(B) = 2.718 / 11.756 ≈ 0.231
            P(C) = 1.649 / 11.756 ≈ 0.140
            P(D) = 0
            P(E) = 0
        After top-k, the model is forced to sample only among A, B, C.
        ------------------------------------------------------------
        6) Final Token Selection
        Two common strategies:
        Greedy:
            next_token = argmax(probs)
            → Always picks the highest probability (A here)
        Sampling:
            next_token = multinomial(probs)
            → Randomly selects based on probability distribution
        ------------------------------------------------------------
        7) Summary
        For 3 input tokens:
            Forward logits shape: (1, 3, 5)
                → Predictions at every position
            Next-token logits shape: (1, 5)
                → Distribution used for generation
            Top-k masking restricts candidate tokens
                → Prevents low-probability tokens from being sampled
        This is exactly how autoregressive language models generate text step-by-step.
        """

        self.eval()
        prompt_len = idx.shape[1]

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond, targets=None)
            # print(logits.shape) # torch.Size([1, 3, 50257]) T = 3
            logits = logits[:, -1, :] / max(temperature, 1e-8)
            # print(logits.shape) # torch.Size([1, 50257]) --> T last token pos

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                # print("sorted top_k vocab: ", v) #  tensor([[23.2463,  5.7896,  5.0543,  4.6729,  4.3874]])
                # print("last position vocab: ", v[:, [-1]],) #  tensor([[4.3874]])
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(logits, dim=-1)
            if greedy:
                next_id = torch.argmax(probs, dim=-1, keepdim=True)  # Pick the token with the highest probability.
            else:
                next_id = torch.multinomial(probs, num_samples=1)  # Randomly sample according to probabilities.

            idx = torch.cat([idx, next_id], dim=1)
        return idx[:, prompt_len:]

    @torch.no_grad()
    def generate_stream(
            self,
            prompt,
            max_new_tokens=80,
            temperature=0.8,
            top_k=50,
            greedy=False,
            stop_on_eos=True,

    ):
        self.eval()
        device = next(self.parameters()).device
        tokenizer = BaseTokenizer().tokenizer
        eos_id = tokenizer.eos_token_id

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]          # (B, Tcond)
            logits, _ = self(idx_cond, targets=None)      # (B, Tcond, V)
            logits = logits[:, -1, :]
            # logits = logits[:, -1, :] / max(temperature, 1e-8)  # (B, V)

            if top_k is not None:

                # topv, topi = torch.topk(logits, 10, dim=-1)
                # print("top token ids:", topi[0].tolist())
                # print("top token texts:", [repr(tokenizer.decode([i])) for i in topi[0].tolist()])

                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))

            probs = F.softmax(logits, dim=-1)

            if greedy:
                next_id = torch.argmax(probs, dim=-1, keepdim=True)   # (B,1)
            else:
                next_id = torch.multinomial(probs, num_samples=1)     # (B,1)

            # Stop if EOS is generated
            if stop_on_eos and eos_id is not None and next_id.item() == eos_id:
                break

            # ✅ decode ONLY the new token
            token_text = tokenizer.decode(next_id[0].tolist())
            print(token_text, end="", flush=True)

            # append token to context
            idx = torch.cat([idx, next_id], dim=1)

        new_ids = idx[0][len(prompt_ids):]

        print("new token ids:")
        print(new_ids.tolist())

        print("new decoded text:")
        print(repr(tokenizer.decode(new_ids, skip_special_tokens=False)))
        print()  # newline at end
        return idx

# -----------------------------------------------------------------------------
# 6) Helpers
# -----------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_param_names(model: nn.Module) -> list[str]:
  for name, param in model.named_parameters():
      print(name, param.shape)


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
