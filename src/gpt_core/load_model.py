import torch
import os
from gpt_core.base_tokenizer import BaseTokenizer
from gpt_core.gpt import TinyGPT


class ModelLoader(object):

    @staticmethod
    def pick_device():
        # avoids crash/warnings when driver is too old
        if torch.cuda.is_available():
            try:
                _ = torch.zeros(1).cuda()
                return "cuda"
            except Exception:
                return "cpu"
        return "cpu"

    @staticmethod
    def save_after_training(model, save_path: str,  log=True):
        """
        Save checkpoint after training so you can resume training later.
        Saves: model weights + architecture config + restricted vocab mapping.
        """
        ckpt = {
            "model_state_dict": model.state_dict(),
            "config": {
                "vocab_size": model.vocab_size,
                "block_size": model.block_size,
                "d_model": model.d_model,
                "n_heads": model.n_heads,
                "n_layers": model.n_layers,
                "dropout": model.dropout,
                "batch_size": model.batch_size,
            },
            # "allowed_base_ids": tok.allowed_base_ids,  # IMPORTANT for RestrictedBPETokenizer
        }
        torch.save(ckpt, save_path)
        if log:
            print(f"[SAVE] wrote checkpoint to {save_path}")

    @staticmethod
    def ckpt_exists(path: str) -> bool:
        return os.path.exists(path)

    @staticmethod
    def load_tinygpt_ckpt(ckpt_path: str, device="cpu"):
        """
        Load tinygpt_ckpt.pt (model + tok + cfg).
        """

        if ModelLoader.ckpt_exists(ckpt_path):
            print(f"[LOAD] loading {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=device)
            model = TinyGPT(**ckpt["config"]).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            return model
        return TinyGPT(vocab_size=BaseTokenizer().tokenizer.vocab_size).to(device)