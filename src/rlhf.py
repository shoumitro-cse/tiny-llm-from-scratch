import copy
import torch
import torch.nn.functional as F

from gpt_core.base_tokenizer import BaseTokenizer
from gpt_core.gpt import RewardModel, sample_answer, logprob_of_sequence
from gpt_core.datasets.rlhf_dataset import prefs
from gpt_core.load_model import ModelLoader

CKPT_PATH = "gpt_core/tinygpt_ckpt.pt"


def main():
    torch.manual_seed(0)
    device = "cpu"

    print("[RLHF] Loading tinygpt_ckpt.pt ...")
    model = ModelLoader.load_tinygpt_ckpt(CKPT_PATH, device=device)
    tok = BaseTokenizer().tokenizer
    d_model = model.d_model

    # reference model (frozen)
    ref_model = copy.deepcopy(model).eval().to(device)
    for p in ref_model.parameters():
        p.requires_grad = False

    # reward model
    rm_base = copy.deepcopy(model).to(device)
    rm = RewardModel(rm_base, d_model=d_model).to(device)
    rm_opt = torch.optim.AdamW(rm.parameters(), lr=1e-4)

    def encode_prompt_answer(prompt_text: str, answer_text: str):
        ids = tok.encode(prompt_text + answer_text)
        return torch.tensor([ids], dtype=torch.long, device=device)

    # A) Train reward model
    rm.train()
    rm_steps = 300
    for step in range(1, rm_steps + 1):
        ex = prefs[(step - 1) % len(prefs)]
        chosen_ids = encode_prompt_answer(ex["prompt"], ex["chosen"])
        rejected_ids = encode_prompt_answer(ex["prompt"], ex["rejected"])

        r_ch = rm(chosen_ids)
        r_rj = rm(rejected_ids)
        loss = -F.logsigmoid(r_ch - r_rj).mean()

        rm_opt.zero_grad(set_to_none=True)
        loss.backward()
        rm_opt.step()

        if step % 100 == 0:
            print(f"[RM] step {step}/{rm_steps} loss={loss.item():.4f}")

    rm.eval()

    # B) Policy update (toy REINFORCE + KL-ish)
    beta_kl = 0.02
    rl_opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()

    def rollout_and_update(prompt_text: str, max_new_tokens=20):
        prompt_ids = torch.tensor([tok.encode(prompt_text)], dtype=torch.long, device=device)

        full_ids = sample_answer(model, prompt_ids, max_new_tokens=max_new_tokens, temperature=1.0, top_k=20)

        with torch.no_grad():
            reward = rm(full_ids).item()

        logp_cur = logprob_of_sequence(model, full_ids)
        with torch.no_grad():
            logp_ref = logprob_of_sequence(ref_model, full_ids)

        kl_approx = (logp_cur - logp_ref)
        loss = -(reward * logp_cur - beta_kl * kl_approx).mean()

        rl_opt.zero_grad(set_to_none=True)
        loss.backward()
        rl_opt.step()

        return reward, float(loss.item())

    rlhf_steps = 60
    for step in range(1, rlhf_steps + 1):
        ex = prefs[(step - 1) % len(prefs)]
        reward, loss_val = rollout_and_update(ex["prompt"], max_new_tokens=20)

        if step % 10 == 0:
            print(f"[RLHF] step {step}/{rlhf_steps} reward={reward:.3f} loss={loss_val:.4f}")

    ModelLoader.save_after_training(
        model=model,
        save_path=CKPT_PATH,
    )
    print("[RLHF] Saved -> tinygpt_ckpt.pt")


if __name__ == "__main__":
    main()