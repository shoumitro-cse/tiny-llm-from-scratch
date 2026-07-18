# -------------------------
# Datasets
# -------------------------
pretrain_text = ("""
Hello world.
I love cats.
The sky is blue.
The sun is bright.
Deep learning uses neural networks.
Transformers use attention.
Write a Python function to add two numbers.
Answer: def add(a,b): return a+b
Write a Python function to reverse a string.
Answer: def rev(s): return s[::-1]
Write a Python function to check prime.
Answer: def is_prime(n):
    if n < 2: return False
    for i in range(2, int(n**0.5)+1):
        if n % i == 0: return False
    return True
""" * 20).strip() + "\n"

