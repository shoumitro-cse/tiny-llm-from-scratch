
sft_pairs = [
    # Basic
    ("Instruction: Say hi.\nAnswer:", " Hi!\n"),
    ("Instruction: 2+2?\nAnswer:", " 4\n"),
    ("Instruction: Reverse 'abc'.\nAnswer:", " cba\n"),
    ("Instruction: What is Python?\nAnswer:", " Python is a programming language.\n"),

    # Math
    ("Instruction: 5 + 7?\nAnswer:", " 12\n"),
    ("Instruction: 10 - 3?\nAnswer:", " 7\n"),
    ("Instruction: 6 * 4?\nAnswer:", " 24\n"),
    ("Instruction: 8 / 2?\nAnswer:", " 4\n"),

    # Python functions
    ("Instruction: Write Python function to add two numbers.\nAnswer:",
    " def add(a, b):\n    return a + b\n"),
    ("Instruction: Write Python function to subtract two numbers.\nAnswer:",
    " def subtract(a, b):\n    return a - b\n"),
    ("Instruction: Write Python function to multiply two numbers.\nAnswer:",
    " def multiply(a, b):\n    return a * b\n"),
    ("Instruction: Write Python function to reverse a string.\nAnswer:",
    " def reverse_string(s):\n    return s[::-1]\n"),
    ("Instruction: Write Python function to check if number is even.\nAnswer:",
    " def is_even(n):\n    return n % 2 == 0\n"),

    # Simple knowledge
    ("Instruction: What is the capital of France?\nAnswer:", " Paris\n"),
    ("Instruction: What color is the sky?\nAnswer:", " Blue\n"),
    ("Instruction: What do cats say?\nAnswer:", " Meow\n"),
    ("Instruction: What do dogs say?\nAnswer:", " Woof\n"),

    # Tiny explanations
    ("Instruction: What is AI?\nAnswer:",
    " AI stands for Artificial Intelligence.\n"),
    ("Instruction: What is machine learning?\nAnswer:",
    " Machine learning is a method of training models using data.\n"),
    ("Instruction: What is a variable in Python?\nAnswer:",
    " A variable stores a value in Python.\n"),

    # String operations
    ("Instruction: Uppercase 'hello'.\nAnswer:", " HELLO\n"),
    ("Instruction: Lowercase 'WORLD'.\nAnswer:", " world\n"),
    ("Instruction: Length of 'cat'?\nAnswer:", " 3\n"),

    # Logical
    ("Instruction: Is 10 greater than 5?\nAnswer:", " Yes\n"),
    ("Instruction: Is 3 greater than 9?\nAnswer:", " No\n"),
]

sft_text = ""

for instr, ans in sft_pairs:
    sft_text += instr + ans + "\n"