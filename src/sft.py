"""
nohup caffeinate -dims python -u sft.py > train.log 2>&1 &
ps aux | grep python
pgrep -af "python -u sft.py"
kill <PID>
tail -n 50 -f train.log
"""
import math
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from gpt_core.base_tokenizer import PackedSFTDataset, BaseTokenizer
import re
import time
import torch
from gpt_core.load_model import ModelLoader
from torch.utils.data import Dataset, DataLoader
from concurrent.futures import ThreadPoolExecutor
import glob
from itertools import chain
from datasets import concatenate_datasets
from datasets import load_dataset

# total available CPU cores
CPU_COUNT = os.cpu_count() or 1

# use half of CPU cores for DataLoader workers
# for some systems, 0 may actually be faster, so benchmark later
NUM_WORKERS = max(1, CPU_COUNT // 2)
print("NUM_WORKERS: ", NUM_WORKERS)

# allow PyTorch CPU ops to use multiple threads
torch.set_num_threads(CPU_COUNT)

# inter-op threads control parallelism between independent ops
torch.set_num_interop_threads(min(4, CPU_COUNT))


class SFTTrainer(BaseTokenizer):
    best_dir = "gpt_core/train_best_model"
    epoch_backup_dir = "gpt_core/train_best_model/epoch_backup"

    @classmethod
    def find_best_checkpoint(cls, best_dir=None):
        if best_dir is None:
            best_dir = cls.best_dir

        if not os.path.exists(best_dir):
            return "", None, None

        files = [
            f for f in os.listdir(best_dir)
            if f.startswith("tinygpt_ckpt_") and f.endswith(".pt")
        ]

        if not files:
            return "", None, None

        pattern = re.compile(r"^tinygpt_ckpt_(\d+)_(\d+\.\d+)\.pt$")
        parsed = []

        for fname in files:
            m = pattern.match(fname)
            if not m:
                continue

            step = int(m.group(1))
            loss = float(m.group(2))
            path = os.path.join(best_dir, fname)
            parsed.append((path, step, loss))

        if not parsed:
            return "", None, None

        if len(parsed) > 1:
            print(f"[ALERT] multiple checkpoint files found in {best_dir}", flush=True)
            for path, step, loss in parsed:
                print(f"  - path={path} | step={step} | loss={loss:.6f}", flush=True)

        best_path, best_step, best_loss = sorted(parsed, key=lambda x: (x[2], -x[1]))[0]
        return best_path, best_step, best_loss

    @staticmethod
    def step_logger(
            step,
            start_time,
            last_log_time,
            total_steps,
            opt,
            loss_value,
            best_loss,
            best_step,
            log_interval
    ):
        now = time.time()

        # time for last interval (dynamic)
        interval_time = now - last_log_time
        interval_mins = interval_time / 60

        total_elapsed = now - start_time
        avg_time_per_step = total_elapsed / step

        remaining_steps = total_steps - step
        eta_seconds = remaining_steps * avg_time_per_step
        eta_minutes = eta_seconds / 60
        eta_hours = eta_seconds / 3600

        current_lr = opt.param_groups[0]["lr"]

        print(
            f"[SFT] step {step}/{total_steps} "
            f"loss={loss_value:.4f} | "
            f"best={best_loss:.6f} at step {best_step} | "
            f"lr={current_lr:.8f} | "
            f"{log_interval} steps: {interval_mins:.2f} min | "
            f"ETA: {eta_minutes:.2f} min ({eta_hours:.2f} hr)",
            flush=True
        )

        return now

    @classmethod
    def save_epoch_backup(cls, model, epoch_num, step, loss_value):
        os.makedirs(cls.epoch_backup_dir, exist_ok=True)

        # Delete previous backups
        old_backups = glob.glob(os.path.join(cls.epoch_backup_dir, "tinygpt_epoch_*.pt"))
        for old_file in old_backups:
            try:
                os.remove(old_file)
                print(f"[SFT] deleted old epoch backup: {old_file}", flush=True)
            except OSError as e:
                print(f"[SFT] failed to delete old backup {old_file}: {e}", flush=True)

        backup_path = os.path.join(
            cls.epoch_backup_dir,
            f"tinygpt_epoch_{epoch_num}_step_{step}_loss_{loss_value:.6f}.pt"
        )

        ModelLoader.save_after_training(
            model=model,
            save_path=backup_path,
        )

        print(f"[SFT] epoch backup saved: {backup_path}", flush=True)
        return backup_path

    def build_lr_lambda(self, total_steps, warmup_steps):
        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step + 1) / float(warmup_steps)

            progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            progress = min(progress, 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return lr_lambda

    def train_sft_model(
        self,
        input_ids,
        label_ids,
        prev_best_step,
        prev_best_loss,
        ckpt_path,
        target_best_loss=0.1,
        num_epochs=1,
    ):
        device = "cpu"  # train on CPU

        print(f"[SFT] Loading model has finished from path='{ckpt_path}' ...", flush=True)
        model = ModelLoader.load_tinygpt_ckpt(ckpt_path, device=device)

        # build dataset of sliding token windows
        dataset = PackedSFTDataset(
            input_ids=input_ids,
            labels=label_ids,
            block_size=model.block_size,
        )

        # safety check: prevent infinite loop if dataset is empty
        if len(dataset) <= 0:
            raise ValueError(
                f"SFTDataset is empty, "
                f"block_size={model.block_size}"
            )

        # DataLoader prepares batches, optionally using worker processes
        loader = DataLoader(
            dataset,
            batch_size=model.batch_size,
            shuffle=False,          # randomize sample order each pass
            num_workers=NUM_WORKERS,
            pin_memory=False,      # useful mainly for GPU, not needed for CPU
            drop_last=False         # keep batch size consistent
        )

        # safety check: if no full batch can be formed, fail early
        if len(loader) == 0:
            raise ValueError("DataLoader produced zero batches.")

        # 1e-4 → small models
        # 5e-5 → medium models
        # 2e-5 → large models
        opt = torch.optim.AdamW(
            model.parameters(),   # model weights to update
            lr=5e-5,              # learning rate
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.01     # keep weights from growing too much
        )

        steps_per_epoch = len(loader)
        initial_num_epochs = 1
        total_steps = steps_per_epoch * initial_num_epochs
        print("steps_per_epoch: ", steps_per_epoch, flush=True)

        # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        #     opt,               # optimizer whose LR will change over time
        #     T_max=total_steps  # total steps for cosine LR decay
        # )

        warmup_steps = max(1, int(0.03 * total_steps))
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=self.build_lr_lambda(total_steps, warmup_steps)
        )

        model.train()  # put model in training mode

        best_loss = prev_best_loss if prev_best_loss is not None else float("inf")  # old best loss if available
        best_step = prev_best_step if prev_best_step is not None else 0              # old best step if available
        best_model_path = ckpt_path  # start from current checkpoint path
        os.makedirs(self.best_dir, exist_ok=True)

        start_time = time.time()     # training start time
        last_log_time = start_time   # last log print time
        found_new_best = False       # did this run beat previous best?
        num_epochs_used = 1          # how many times extra steps were added

        print("Training...", flush=True)

        step = 0
        stop_training = False
        log_interval = 50
        while step < total_steps:
            for xb, yb in loader:

                # stop before doing extra work
                if step >= total_steps or stop_training:
                    break

                step += 1

                # move batch tensors to device
                xb = xb.to(device)
                yb = yb.to(device)

                _, loss = model(xb, yb)   # forward pass and compute loss
                loss_value = loss.item()  # tensor -> float

                opt.zero_grad(set_to_none=True)                    # clear old gradients
                loss.backward()                                    # compute new gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stop very large gradients
                opt.step()                                         # update model weights
                scheduler.step()                                   # update learning rate

                if loss_value < best_loss:  # save only when current loss is the best so far
                    old_best_path = best_model_path

                    best_loss = loss_value
                    best_step = step

                    filename = f"tinygpt_ckpt_{step}_{loss_value:.6f}.pt"
                    best_model_path = os.path.join(self.best_dir, filename)

                    ModelLoader.save_after_training(
                        model=model,
                        save_path=best_model_path,
                    )  # save current best model

                    # remove previous global best checkpoint only if it is inside best_dir
                    if (
                        old_best_path
                        and old_best_path != best_model_path
                        and os.path.exists(old_best_path)
                        and os.path.dirname(old_best_path) == self.best_dir
                    ):
                        os.remove(old_best_path)

                    found_new_best = True

                    if best_loss <= target_best_loss:  # stop early if target loss is reached
                        print(
                            f"[SFT] target reached: best_loss={best_loss:.6f} <= {target_best_loss}",
                            flush=True
                        )
                        stop_training = True
                        break

                if step % log_interval == 0:
                    last_log_time = self.step_logger(
                        step, start_time, last_log_time, total_steps, opt, loss_value, best_loss, best_step, log_interval
                    )

                # extend training only at the end, with a hard limit on extensions
                if (
                    step == total_steps
                    and num_epochs_used < num_epochs
                    and (not found_new_best or best_loss > target_best_loss)
                ):
                    print(
                        f"[SFT] extending training by 1 epoch "
                        f"(found_new_best={found_new_best}, best_loss={best_loss:.6f}, "
                        f"target={target_best_loss}, num_epochs_used={num_epochs_used}/{num_epochs})",
                        flush=True
                    )
                    self.save_epoch_backup(model, num_epochs_used, step, loss_value)
                    num_epochs_used += 1
                    total_steps += steps_per_epoch
                    # Why last_epoch=step-1
                    # Because you already completed step optimizer steps, so the scheduler resumes from
                    # the current global step instead of restarting from zero.
                    scheduler = torch.optim.lr_scheduler.LambdaLR(
                        opt,
                        lr_lambda=self.build_lr_lambda(total_steps, warmup_steps),
                        last_epoch=step - 1,
                    )

            if stop_training:
                break

        print(f"[SFT] Best model: step={best_step}, loss={best_loss:.6f}", flush=True)
        print(f"[SFT] Best path: {best_model_path}", flush=True)
        return best_model_path, best_step, best_loss

    def tokenize_sft_dataset_chunk_parallel(self, train_ds, start, end, num_workers=None):
        rows = train_ds.select(range(start, end))
        eos_id = self.tokenizer.eos_token_id

        def tokenize_one(row):
            eos = [eos_id] if eos_id is not None else []

            prefix_ids = self.tokenizer.encode(row["prompt"], add_special_tokens=False)
            response_ids = self.tokenizer.encode(str(row["target"]), add_special_tokens=False)

            input_ids = prefix_ids + response_ids + eos
            labels = [-100] * len(prefix_ids) + response_ids + eos

            return input_ids, labels

        if num_workers is None:
            # num_workers = min(16, (os.cpu_count() or 1))
            num_workers = 16
            print("tokenize num_workers: ", num_workers)

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(tokenize_one, rows))

        all_input_ids = list(chain.from_iterable(x[0] for x in results))
        all_labels = list(chain.from_iterable(x[1] for x in results))

        return (
            torch.tensor(all_input_ids, dtype=torch.long),
            torch.tensor(all_labels, dtype=torch.long),
        )

    def run(self, ds):
        torch.manual_seed(0)  # set seed once for the whole run

        print("len(ds)", len(ds), flush=True)

        # chunk_size = min(1000, len(train_ds))
        chunk_size = len(ds)

        current_ckpt_path, prev_best_step, prev_best_loss = self.find_best_checkpoint()

        for start in range(0, len(ds), chunk_size):
            token_start_time = time.time()
            print("[SFT] tokenization started.....", flush=True)
            end = min(start + chunk_size, len(ds))
            input_ids, label_ids = self.tokenize_sft_dataset_chunk_parallel(ds, start, end)
            token_total_seconds = time.time() - token_start_time
            token_total_minutes = token_total_seconds / 60
            print(
                f"[SFT] tokenization finished in {token_total_seconds:.2f} sec ({token_total_minutes:.2f} min)",
                flush=True
            )

            print(f"Training chunk: {start} -> {end - 1}", flush=True)

            current_ckpt_path, prev_best_step, prev_best_loss = self.train_sft_model(
                input_ids, label_ids,
                prev_best_step=prev_best_step,
                prev_best_loss=prev_best_loss,
                ckpt_path=current_ckpt_path,
                num_epochs=3,
            )


if __name__ == "__main__":

    def map_ds1(row):
        return {
            "prompt": f"Instruction:\n{row['instruction']}\nResponse:\n",
            "target": row["response"],
        }


    def map_ds2(row):
        return {
            "prompt": f"Question:\n{row['question']}\nAnswer:\n",
            "target": row["answer"],
        }

    def map_ds3(row):
        return {
            "prompt": f"System:\n{row['system']}\nInstruction:\n{row['instruction']}\nResponse:\n",
            "target": row["output"],
        }


    ds1 = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    ds2 = load_dataset("glaiveai/glaive-code-assistant", split="train")

    ds1 = ds1.map(map_ds1, remove_columns=ds1.column_names)
    ds2 = ds2.map(map_ds2, remove_columns=ds2.column_names)
    ds = concatenate_datasets([ds2, ds1]).shuffle(seed=42)

    # ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    # ds = ds.map(map_ds1, remove_columns=ds.column_names)

    # ds = load_dataset("glaiveai/glaive-code-assistant", split="train")
    # ds = ds.map(map_ds2, remove_columns=ds.column_names)

    # ds = load_dataset("jtatman/python-code-dataset-500k", split="train")
    # ds = ds.map(map_ds3, remove_columns=ds.column_names)

    SFTTrainer().run(ds)
