
from gpt_core.gpt import *
from gpt_core.datasets.pretrain_dataset import *
from gpt_core.datasets.sft_dataset import *
from gpt_core.datasets.rlhf_dataset import *
import copy
import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast
from gpt_core.load_model import ModelLoader


# -----------------------------------------------------------------------------
# 8) Main: build data, tokenize, train in 3 phases
# -----------------------------------------------------------------------------

def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------
    # Build restricted vocab from ALL text used
    # -------------------------
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.model_max_length = 10 ** 9  # silence "3159 > 1024" warning

    data_ids_pre = torch.tensor(tok.encode(pretrain_text), dtype=torch.long)
    data_ids_sft = torch.tensor(tok.encode(sft_text), dtype=torch.long)

    print("Device:", device)
    print("Restricted vocab_size:", tok.vocab_size)
    print("Pretrain tokens:", len(data_ids_pre))
    print("SFT tokens:", len(data_ids_sft))

    # -------------------------
    # Build model
    # -------------------------
    model = TinyGPT(vocab_size=tok.vocab_size).to(device)
    print(f"Total params: {count_params(model):,} (~{count_params(model)/1e6:.2f}M)")

    # -----------------------------------------------------------------------------
    # 🟢 Phase 1: Pretraining (CrossEntropy next-token)
    # -----------------------------------------------------------------------------
    print("\n" + "=" * 40)
    print("PHASE 1: PRETRAIN (next-token CrossEntropy)")
    print("=" * 40)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    pre_steps = 300
    print("Training.....")
    for step in range(1, pre_steps + 1):
        # block_size = min(block_size, len(data_ids_pre) - 2),
        xb, yb = model.get_batch(data_ids_pre, device=device)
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
    print("\n" + "=" * 40)
    print("PHASE 2: SFT (instruction -> answer, still CrossEntropy)")
    print("=" * 40)

    model.train()
    sft_steps = 300
    print("Training.....")
    for step in range(1, sft_steps + 1):
        # xb, yb = get_batch(data_ids_sft, block_size=min(block_size, len(data_ids_sft) - 2), batch_size=16, device=device)
        xb, yb = model.get_batch(data_ids_pre, device=device)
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
    print("\n" + "=" * 40)
    print("PHASE 3: TOY RLHF (Reward Model + REINFORCE + KL)")
    print("=" * 40)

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

    ModelLoader.save_after_training(
        model=model,
        save_path="gpt_core/tinygpt_ckpt.pt",
    )


if __name__ == "__main__":
    main()