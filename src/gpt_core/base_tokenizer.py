from functools import cached_property

from torch.utils.data import Dataset, DataLoader
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2TokenizerFast
import tiktoken
from torch.utils.data import Dataset


class BaseTokenizer:

    @cached_property
    def tokenizer(self):
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        tok.model_max_length = 10 ** 9  # silence "3159 > 1024" warning
        return tok


# class PackedSFTDataset(Dataset):
#     """
#     Packed Non-Overlapping Dataset for Causal Language Model Training
#
#     This dataset assumes all training records are already tokenized and
#     concatenated into a single long token stream (data_ids). Typically
#     records are separated with an EOS token during packing.
#
#     Example packed token stream:
#         data_ids = [t0, t1, t2, ..., t99]
#     If:
#         block_size = 10
#
#     Samples are created using NON-OVERLAPPING blocks:
#         sample1 → tokens[0..9]
#         sample2 → tokens[10..19]
#         sample3 → tokens[20..29]
#         ...
#         sample10 → tokens[90..99]
#
#     Even with non-overlapping blocks, causal language modeling still
#     predicts the next token inside each block.
#
#     For each sample:
#         x = data_ids[start : start + block_size]
#         y = data_ids[start + 1 : start + block_size + 1]
#
#     Example sample:
#         x = [t0, t1, t2, ..., t9]
#         y = [t1, t2, t3, ..., t10]
#     So:
#         x length = block_size
#         y length = block_size
#
#     The difference from sliding window datasets is ONLY how the next
#     sample starts.
#
#     Sliding window:
#         next sample starts at token t1
#
#     Non-overlapping:
#         next sample starts at token t10
#     ------------------------------------------------
#     Example Training Setup
#         total_tokens = 100
#         block_size = 10
#         batch_size = 3
#         num_epochs = 3
#     Number of samples:
#         num_samples = total_tokens // block_size
#                     = 100 // 10
#                     = 10
#     Dataset produces:
#         sample1  [0..9]
#         sample2  [10..19]
#         sample3  [20..29]
#         ...
#         sample10 [90..99]
#     Steps per epoch:
#         steps_per_epoch = ceil(num_samples / batch_size)
#                         = ceil(10 / 3)
#                         = 4
#     Total training steps:
#         total_steps = steps_per_epoch * num_epochs
#                     = 4 * 3
#                     = 12
#     Summary:
#         num_samples      = 10
#         steps_per_epoch  = 4
#         total_steps      = 12
#     This approach is commonly used in large-scale LLM training because it:
#         • avoids heavy overlap between samples
#         • improves training speed
#         • reduces duplicated training tokens
#         • works well with sequence packing
#     """
#
#     def __init__(self, data_ids, block_size):
#         self.data_ids = data_ids
#         self.block_size = block_size
#
#     def __len__(self):   # total number of valid samples
#         return (len(self.data_ids) - 1) // self.block_size
#
#     def __getitem__(self, idx):
#         start = idx * self.block_size
#         x = self.data_ids[start:start + self.block_size]
#         y = self.data_ids[start + 1:start + self.block_size + 1]
#         return x, y

class PackedSFTDataset(Dataset):
    """
    Packed non-overlapping SFT dataset with response-only loss.

    x = input token ids
    y = next-token labels for loss

    Tokens masked with -100 in y are ignored by cross-entropy loss.

    Important:
    - x uses tokens from [start : start + block_size]
    - y uses labels from [start + 1 : start + block_size + 1]

    This 1-token shift is required for causal / next-token prediction.
    """

    def __init__(self, input_ids, labels, block_size):
        self.input_ids = input_ids
        self.labels = labels
        self.block_size = block_size

    def __len__(self):
        # need one extra token position for next-token target shift
        return (len(self.input_ids) - 1) // self.block_size

    def __getitem__(self, idx):
        start = idx * self.block_size
        end = start + self.block_size

        # model input tokens
        x = self.input_ids[start:end]

        # next-token targets, shifted by 1 position
        y = self.labels[start + 1:end + 1]

        return x, y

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


class TikTokenizer:
    def __init__(self, encoding_name="gpt2"):
        self.enc = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.enc.n_vocab

    def encode(self, text: str) -> list[int]:
        return self.enc.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)

    def decode_token(self, tid: int) -> str:
        return self.enc.decode([tid])


class SFTSlideWindowDataset(Dataset):
    """
    Dataset for causal language modeling / next-token prediction.

    This dataset takes one long 1D token sequence and creates many
    overlapping training samples from it.

    One sample = one sliding window returned by `__getitem__(idx)`.

    Each sample returns:
        x = tokens[idx : idx + block_size]
        y = tokens[idx + 1 : idx + block_size + 1]

    So `y` is the same sequence as `x`, shifted by one token to the left.
    The model learns to predict the next token at every position.

    Example
    -------
    Suppose the text is:

        I like cats.
        You like dogs.
        We like animals.

    After tokenization, it may become something like:

        [101, 55, 88, 9, 202, 55, 77, 9, 303, 55, 999, 9]

    If:
        block_size = 4

    then the first few dataset samples are:

        sample 1 (idx = 0)
        x = [101, 55, 88, 9]
        y = [55, 88, 9, 202]

        sample 2 (idx = 1)
        x = [55, 88, 9, 202]
        y = [88, 9, 202, 55]

        sample 3 (idx = 2)
        x = [88, 9, 202, 55]
        y = [9, 202, 55, 77]

    Important
    ---------
    This dataset works on a continuous token stream.
    It does not automatically respect sentence boundaries.
    It simply slides one token at a time across the full token sequence.

    Meaning of block_size
    ---------------------
    `block_size` is the number of tokens inside one sample.

    Meaning of batch_size
    ---------------------
    `batch_size` is not defined inside this dataset.
    It is used later by `DataLoader`.

    A batch is a group of multiple samples.

    For example, if:
        block_size = 4
        batch_size = 3

    then one batch may contain these 3 samples:
    batch_size = 3 means DataLoader groups 3 samples into one batch
    xb = [
        [101, 55, 88, 9],    # sample 1 -> idx=0 -> x
        [55, 88, 9, 202],    # sample 2 -> idx=1 -> x
        [88, 9, 202, 55],    # sample 3 -> idx=2 -> x
    ]

    yb = [
        [55, 88, 9, 202],    # sample 1 -> idx=0 -> y
        [88, 9, 202, 55],    # sample 2 -> idx=1 -> y
        [9, 202, 55, 77],    # sample 3 -> idx=2 -> y
    ]

    and the tensor shapes would be:

        xb.shape = [3, 4]
        yb.shape = [3, 4]

    So:
        - one sample shape is [block_size]
        - one batch shape is [batch_size, block_size]

    In summary
    ----------
    - all text is tokenized into one long token stream
    - block_size decides how many tokens go into one sample
    - this dataset creates overlapping sliding samples
    - batch_size decides how many samples are grouped into one training step
    """

    def __init__(self, data_ids, block_size):
        """
        Args:
            data_ids: 1D tensor of token ids.
            block_size: Number of tokens per sample.
        """
        self.data_ids = data_ids
        self.block_size = block_size

    def __len__(self):
        """
        Return the number of valid sliding-window samples.

        We need:
            x = data_ids[idx : idx + block_size]
            y = data_ids[idx + 1 : idx + block_size + 1]

        So the last valid index must leave enough room for both x and y.
        """
        return len(self.data_ids) - self.block_size - 1

    def __getitem__(self, idx):
        """
        Return one training sample.

        Args:
            idx: Start position of the sliding window.

        Returns:
            x: Input token sequence of length `block_size`.
            y: Target token sequence of length `block_size`,
               shifted by one token relative to `x`.
        """
        # input tokens for one sample
        x = self.data_ids[idx:idx + self.block_size]

        # target tokens for the same sample, shifted by one position
        y = self.data_ids[idx + 1:idx + self.block_size + 1]

        return x, y