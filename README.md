# TinyLLM / TinyGPT

TinyLLM is a small educational GPT-style project that shows the full flow of a tiny language model: training, inference, and visual explanations of how gradients and dimensions relate to model behavior.

## What is included

- `src/` - main Python source code for the model, datasets, training, and utilities
- `inference/` - example inference figures
- `training/` - example training figures
- `d:dx/` - derivative and slope visualizations used to explain optimization
- `src/dim/` - 1D, 2D, 3D, 4D, 5D, and N-D examples for explaining embeddings and parameter space
- `TinyGPT_LLM.ipynb` - notebook-style explanation of TinyGPT concepts
- `TinyGPT_3_main_training_method.ipynb` / `.py` - explanation of the main training stages

## Project idea

This repo is built to explain how a tiny GPT works in practice and in intuition. It combines:

- token embedding and transformer blocks
- next-token pretraining
- supervised fine-tuning
- a toy RLHF-style stage
- simple geometric demonstrations of loss, slope, and high-dimensional weight space

## Main training flow

The main training script is `src/train.py`. It demonstrates a three-phase workflow:

1. Pretraining on text for next-token prediction
2. SFT-style training on instruction-answer data
3. Toy RLHF using a reward model plus a policy update step

Related focused scripts are also included:

- `src/pretrain.py` - pretraining only
- `src/sft.py` - supervised fine-tuning only
- `src/rlhf.py` - toy RLHF only

## Inference

Inference in this repo is about loading a saved checkpoint and generating text from a prompt.

The model code and checkpoint helpers live in `src/gpt_core/`:

- `src/gpt_core/gpt.py` - TinyGPT model, generation, and reward-model utilities
- `src/gpt_core/load_model.py` - checkpoint loading and saving
- `src/gpt_core/base_tokenizer.py` - tokenizer and packed dataset helpers

Typical inference flow:

1. Load a checkpoint
2. Tokenize the prompt
3. Run autoregressive generation
4. Decode the output tokens back to text

## Training

Training code is split by stage so each part can be studied independently:

- `src/train.py` combines the full training story
- `src/pretrain.py` trains on raw text
- `src/sft.py` trains on instruction-style examples
- `src/rlhf.py` performs the toy preference-based alignment stage

The code uses PyTorch and Hugging Face tokenization / dataset utilities.

## d:dx and dim

These folders are there to explain the math visually:

- `d:dx/` focuses on derivatives, slope, tangent lines, and why gradient descent moves weights downhill
- `src/dim/` shows how a point can live in 1D, 2D, 3D, 4D, 5D, or N-dimensional space

That material is meant to connect simple linear examples to TinyGPT parameter space. The goal is to make the jump from one weight to many weights easier to understand.

## Files worth opening first

- `src/gpt_example.py` - conceptual GPT math and architecture explanation
- `src/train.py` - end-to-end training example
- `src/sft.py` - longer SFT training pipeline
- `src/dim/nD_space.py` - simple N-dimensional weight update demo
- `TinyGPT_3_main_training_method.py` - readable training-method overview

## Requirements

The code references PyTorch, Transformers, and Datasets. A typical environment will need:

- `torch`
- `transformers`
- `datasets`

Some scripts also assume a local checkpoint path under `src/gpt_core/`.

## Notes

- This is an educational project, so several files are demonstrations rather than production training pipelines.
- Some scripts print internal tensors and intermediate values to make the learning process easier to inspect.
- The repo already includes generated images and example checkpoints for reference.
