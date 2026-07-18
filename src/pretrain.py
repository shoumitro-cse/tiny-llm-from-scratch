import torch

from gpt_core.base_tokenizer import BaseTokenizer
from gpt_core.datasets.pretrain_dataset import pretrain_text
from gpt_core.load_model import ModelLoader

CKPT_PATH = "gpt_core/tinygpt_ckpt.pt"

def main():
    torch.manual_seed(0)
    device = "cpu"  # stable

    model = ModelLoader.load_tinygpt_ckpt(CKPT_PATH, device=device)

    tok = BaseTokenizer().tokenizer
    data_ids_pre = torch.tensor(tok.encode(pretrain_text), dtype=torch.long)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    pre_steps = 300
    print("\n\n\nTraining...")
    for step in range(1, pre_steps + 1):
        xb, yb = model.get_batch(
            data_ids_pre,
            # block_size=min(cfg["block_size"], len(data_ids_pre) - 2),
            # batch_size=16,
            device=device,
        )
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            print(f"[PRE] step {step}/{pre_steps} loss={loss.item():.4f}")

    ModelLoader.save_after_training(
        model=model,
        save_path=CKPT_PATH,
    )
    print("[PRE] Saved -> tinygpt_ckpt.pt")


if __name__ == "__main__":
    main()

