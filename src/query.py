import torch
import os
from gpt_core.base_tokenizer import BaseTokenizer
from gpt_core.load_model import ModelLoader
from sft import SFTTrainer

os.environ["CUDA_VISIBLE_DEVICES"] = ""
# CKPT_PATH = "gpt_core/old/tinygpt_ckpt.pt"
current_ckpt_path = "gpt_core/train_best_model/epoch_backup/tinygpt_epoch_1_step_8360_loss_3.250190.pt"
# current_ckpt_path, prev_best_step, prev_best_loss = SFTTrainer.find_best_checkpoint()

if __name__ == "__main__":
    device = ModelLoader.pick_device()
    # print("Using device:", device)

    model = ModelLoader.load_tinygpt_ckpt(current_ckpt_path, device=device)

    # Pretraining
    print("--------------------------------")
    # prompt = "Instruction: Write Python function to multiply two numbers.\nAnswer:"
    # prompt = "capital of France"
    # prompt = "8 / 2?"
    # prompt = "What is a variable in Python?"
    # prompt = "What is machine learning?"
    # prompt = "What is AI?"
    # prompt = "Lowercase 'WORLD'."
    prompt = "subtract two numbers"
    # prompt = "the list [20, 69, 37], create an equation that equals 126"
    # prompt = " create an equation that equals something."
    # prompt = " Create a Java class which sorts an array."
    # prompt = "How to solve a mathematical problem?"
    # prompt = "manipulates a color map for visualization."
    # prompt = "How to solve (a+b)^2 equations?"
    # prompt = "How to solve a equation?"
    # prompt = "Using the numbers in the list [1, 15, 7], create an equation that equals 105."
    # prompt = "A 'while' loop rather than the existing 'for' loop, which iterates through the items of an integer list"

    # prompt = ("Instruction:\nPlease amend the subsequent Python script so that it includes a 'while' "
    #           "loop rather than the existing 'for' loop, which iterates through the items of an integer list")
    # prompt = "The script currently has a bug where it attempts to print an object that is outside the bounds of the list. Fix this error and modify the script to use 'while' instead of 'for' loop. Ensure your script correctly handles empty lists."
    # prompt = "i've got this python code from an ocr tool, but it's not working. can you debug it for me?"
    # prompt = "Create a recursive function in Java that predicts the next four elements in the Fibonacci Sequence after a given index, without using any loops or storing previous Fibonnaci sequence values in an array"
    # prompt = "Question:\nHow can I output bold text in Bash?"
    prompt = "What is the relationship and difference between IPython and Jupyter Console?"
    print("Query: ", prompt)
    print("Answer:")
    model.generate_stream(
        prompt,
        max_new_tokens=200,
        temperature=0.8,
        top_k=50,
        greedy=False,
        stop_on_eos=False,
    )


    # # generation after SFT
    # print("-------------SFT-------------------")
    # prompt = "Instruction: What is AI?\nAnswer:"
    # answer, full_text = generate_one_answer(model, tok, prompt)
    # # print("FULL:", full_text)
    # print("prompt:", prompt)
    # print("ANSWER ONLY:\n", answer)
    #
    #
    # # generation after RLHF
    # print("-------------RLHF-------------------")
    # prompt = "Instruction: 2+2?\nAnswer:"
    # answer, full_text = generate_one_answer(model, tok, prompt)
    # # print("FULL:", full_text)
    # print("prompt:", prompt)
    # print("ANSWER ONLY:\n", answer)

