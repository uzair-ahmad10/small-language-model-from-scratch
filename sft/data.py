from datasets import load_dataset
import tiktoken

dataset = load_dataset("0rn0/tinystories-instruct-balanced")
enc = tiktoken.get_encoding("gpt2")


# Define the instruction format. The instruction is the prompt, and the story is the response.
def format_instruction(instruction, response):

  prompt = instruction.strip()
  full_text = prompt + response.strip() + enc.decode([50256]) # 50256 = <|endoftext|>
  return prompt, full_text

  # Tokenize the data
  EOS_TOKEN = enc.eot_token

# Tokenize the each example, with the given model context window (block size)
BLOCK_SIZE = 128
def tokenize_example(example):

  prompt = example['instruction'].strip()
  response = example['response'].strip()

  # tokenize the example (sample)
  prompt_ids = enc.encode_ordinary(prompt)
  response_ids = enc.encode_ordinary(response)

  # Add EOS token to the resposnse at the end
  response_ids.append(enc.eot_token)

  # conbine the prompt and response
  input_ids = prompt_ids + response_ids

  # -1 means that this token will not contribute to the
  labels = [-1] * len(prompt_ids) + response_ids

  # Keep only BLOCK_SIZE + 1 tokens
  input_ids = input_ids[:BLOCK_SIZE + 1]
  labels = labels[:BLOCK_SIZE + 1]

  return {
        "input_ids": input_ids,
        "labels": labels
    }


tokenized_dataset = dataset.map(
    tokenize_example,
    remove_columns=dataset['train'].column_names,
    desc = "Tokenizing the dataset......",
    num_proc=8
    )


import torch
from torch.utils.data import DataLoader

PAD_TOKEN = enc.eot_token

def collate_fn(batch):

    max_len = max(len(item["input_ids"]) for item in batch)

    input_batch = []
    target_batch = []

    for item in batch:

        ids = item["input_ids"]
        labels = item["labels"]

        # Shift inputs and targets
        x = ids[:-1]
        y = labels[1:]

        # Padding
        padding_length = max_len - len(ids)

        x = x + [PAD_TOKEN] * padding_length
        y = y + [-1] * padding_length

        input_batch.append(x)
        target_batch.append(y)

    return (
        torch.tensor(input_batch, dtype=torch.long),
        torch.tensor(target_batch, dtype=torch.long)
    )

BATCH_SIZE = 16

train_loader = DataLoader(
    tokenized_dataset['train'],
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    tokenized_dataset['validation'],
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

X, Y = next(iter(train_loader))

print("Input shape:", X.shape)
print("Target shape:", Y.shape)

print("Input example:", X[0][:20])
print("Target example:", Y[0][:20])