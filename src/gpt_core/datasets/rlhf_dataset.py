
prefs = [
    # Math
    {"prompt": "Instruction: 2+2?\nAnswer:", "chosen": " 4\n", "rejected": " 5\n"},
    {"prompt": "Instruction: 5+7?\nAnswer:", "chosen": " 12\n", "rejected": " 13\n"},
    {"prompt": "Instruction: 10-3?\nAnswer:", "chosen": " 7\n", "rejected": " 6\n"},
    {"prompt": "Instruction: 6*4?\nAnswer:", "chosen": " 24\n", "rejected": " 20\n"},
    {"prompt": "Instruction: 8/2?\nAnswer:", "chosen": " 4\n", "rejected": " 2\n"},

    # Greetings
    {"prompt": "Instruction: Say hi.\nAnswer:", "chosen": " Hi!\n", "rejected": " Bye.\n"},
    {"prompt": "Instruction: Greet the user politely.\nAnswer:",
    "chosen": " Hello! Nice to meet you.\n",
    "rejected": " What?\n"},

    # Reverse string
    {"prompt": "Instruction: Reverse 'abc'.\nAnswer:", "chosen": " cba\n", "rejected": " abc\n"},
    {"prompt": "Instruction: Reverse 'dog'.\nAnswer:", "chosen": " god\n", "rejected": " dog\n"},

    # Python code quality
    {"prompt": "Instruction: Write Python function to add two numbers.\nAnswer:",
    "chosen": " def add(a, b):\n    return a + b\n",
    "rejected": " add numbers\n"},

    {"prompt": "Instruction: Write Python function to reverse string.\nAnswer:",
    "chosen": " def reverse_string(s):\n    return s[::-1]\n",
    "rejected": " return string\n"},

    # Knowledge
    {"prompt": "Instruction: What is the capital of France?\nAnswer:",
    "chosen": " Paris\n",
    "rejected": " London\n"},

    {"prompt": "Instruction: What color is the sky?\nAnswer:",
    "chosen": " Blue\n",
    "rejected": " Green\n"},

    # Logical correctness
    {"prompt": "Instruction: Is 10 greater than 5?\nAnswer:",
    "chosen": " Yes\n",
    "rejected": " No\n"},

    {"prompt": "Instruction: Is 3 greater than 9?\nAnswer:",
    "chosen": " No\n",
    "rejected": " Yes\n"},
]

