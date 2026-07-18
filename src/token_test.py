from datasets import load_dataset, concatenate_datasets
from sft import SFTTrainer


if __name__ == "__main__":
    trainer = SFTTrainer()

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

    # ds1 = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    # ds2 = load_dataset("glaiveai/glaive-code-assistant", split="train")
    #
    # ds1 = ds1.map(map_ds1, remove_columns=ds1.column_names)
    # ds2 = ds2.map(map_ds2, remove_columns=ds2.column_names)
    # ds = concatenate_datasets([ds2, ds1]).shuffle(seed=42)

    # ds = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train")
    # ds = ds.map(map_ds1, remove_columns=ds.column_names)

    ds = load_dataset("glaiveai/glaive-code-assistant", split="train")
    ds = ds.map(map_ds2, remove_columns=ds.column_names)

    print("len(ds)", len(ds), flush=True)

    start = 0
    end = 5   # test only a few rows first

    input_ids, label_ids = trainer.tokenize_sft_dataset_chunk_parallel(
        train_ds=ds,
        start=start,
        end=end,
    )

    print("input_ids shape:", input_ids.shape)
    print("label_ids shape:", label_ids.shape)

    # print("input_ids:", input_ids.tolist())
    # print("label_ids:", label_ids.tolist())

    print("decoded input:")
    print(repr(trainer.tokenizer.decode(input_ids)))

    # # show only non-masked label ids
    # visible_label_ids = [x for x in label_ids.tolist() if x != -100]
    # print("visible_label_ids:", visible_label_ids)
    #
    # if visible_label_ids:
    #     print("decoded visible labels:")
    #     print(repr(trainer.tokenizer.decode(visible_label_ids)))