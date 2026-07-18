import re
from datasets import load_dataset

def build_tinygpt_sft_pairs_from_codealpaca(
    split: str = "train",
    max_samples: int | None = None,
    dataset_name: str = "HuggingFaceH4/CodeAlpaca_20K",
):
    ds = load_dataset(dataset_name, split=split)

    # Optional: debug once
    # print("Columns:", ds.column_names)

    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    pairs: list[tuple[str, str]] = []

    for ex in ds:
        prompt = (ex.get("prompt") or "").strip()
        completion = (ex.get("completion") or "").strip()

        # Skip bad/empty rows
        if not prompt or not completion:
            continue

        # Make sure prompt ends with a response marker
        # if not prompt.rstrip().endswith("### Response:"):
        #     prompt = prompt.rstrip() + "\n### Response:"

        # Your trainer concatenates p + a, so ensure nice boundaries
        pairs.append((prompt + "\n", completion + "\n"))

    return pairs

def extract_last_answer_block(text: str) -> str | None:
    """
    Extract the LAST <answer>...</answer> block from a string.
    Returns formatted block or None if not found.
    """
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if not matches:
        return None
    final = matches[-1].strip()
    return "<answer>\n" + final + "\n</answer>\n"


def build_tinygpt_sft_pairs_from_skillfactory(
    split: str = "train",
    max_samples: int | None = None,
    dataset_name: str = "SkillFactory/SFT_DATA-cd3args-main-Olmo-7B-Instruct-SFT-SkillFactory",
):
    """
    Returns: list[tuple[prompt, answer]]

    prompt format:
        "Instruction: <user content>\nAnswer:"

    answer format:
        " <answer>...\n</answer>\n"
    """
    ds = load_dataset(dataset_name, split=split)

    pairs = []
    for ex in ds:
        conv = ex.get("conversations")
        if not conv:
            continue

        user_text = None
        assistant_text = None

        # Find first user + first assistant (or last assistant; here we use last assistant)
        for m in conv:
            role = m.get("role")
            content = m.get("content")
            if not content:
                continue
            if role == "user" and user_text is None:
                user_text = content
            elif role == "assistant":
                assistant_text = content  # keep last assistant if multiple

        if not user_text or not assistant_text:
            continue

        answer_block = extract_last_answer_block(assistant_text)
        if answer_block is None:
            continue

        prompt = "Instruction: " + user_text.strip() + "\nAnswer:"
        answer = " " + answer_block  # leading space like your style

        pairs.append((prompt, answer))

        if max_samples is not None and len(pairs) >= max_samples:
            break

    return pairs

# pairs = build_tinygpt_sft_pairs_from_skillfactory(max_samples=None)

# print("Total pairs:", len(pairs))
# print("\n--- SAMPLE PROMPT ---\n")
# print(pairs[0][0])
# print("\n--- SAMPLE ANSWER ---\n")
# print(pairs[0][1])