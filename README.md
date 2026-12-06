
![Poster](/public/poster.jfif)

# StoryBee: Small Language Model for Children's Stories

StoryBee is a from-scratch PyTorch language-model project that trains a decoder-only GPT-style model to write short children's stories. The repository contains the complete pretraining and instruction fine-tuning workflow, Jupyter notebook experiments, saved model checkpoints, tokenizer and dataset preparation code, and two Chainlit chat applications.

The project demonstrates the following end-to-end workflow:

1. Pretrain a GPT model on the TinyStories dataset.
2. Convert the pretrained checkpoint for instruction fine-tuning.
3. Fine-tune the model on instruction-and-story pairs.
4. Serve the pretrained or fine-tuned checkpoint through an authenticated Chainlit chat interface.
5. Save chat history and generation steps in SQLite.

---



## Key Features

- Custom GPT-style decoder-only transformer implemented with PyTorch
- GPT-2 tokenizer integration with `tiktoken`
- Causal self-attention with PyTorch scaled dot-product attention when available
- Learned token and positional embeddings
- Tied input and output embedding weights
- Mixed-precision training support for CUDA GPUs
- AdamW optimization, cosine learning-rate decay, warmup, gradient accumulation, and gradient clipping
- TinyStories pretraining
- Instruction-focused supervised fine-tuning (SFT)
- Prompt masking for SFT so prompt tokens do not contribute to the loss
- Automatic checkpoint selection based on validation loss
- Runtime selection and caching of 128-token and 512-token pretraining/SFT checkpoints
- Interactive Chainlit interfaces with:
  - Password authentication
  - Temperature selection
  - Generation-length selection
  - Starter prompts
  - Streaming responses
  - Tokenization and generation steps
  - Resumable chat threads
  - SQLite chat persistence

---

## Applications

### Pretrained Story App

[app.py](app.py) provides general story completion and lets users select between four available checkpoint variants: `pretrain-128.pt`, `sft-128.pt`, `pretrain-512.pt`, and `sft-512.pt`. Loaded models are cached per checkpoint to avoid repeated disk loads. It uses the UI label **StoryBee** and is backed by `chainlit.db`.

Run it from the project root:

```bash
chainlit run app.py -w
```

### Instruction-Fine-Tuned Story App

[sft_app.py](sft_app.py) loads `best_sft_model.pt` and provides instruction-following story generation. It is backed by `chainlit_sft.db`.

Run it from the project root:

```bash
chainlit run sft_app.py -w
```

The `-w` flag enables Chainlit watch mode for development.

### Demo Credentials

The applications contain demo-only credentials in their source code:

| Username | Password | Role |
|---|---|---|
| `admin` | `admin` | admin |
| `user@example.com` | `password123` | user |

These credentials are not suitable for production. Replace the in-file user dictionary with a real identity provider or securely managed user database before deployment.

---

## Model Architecture

![GPT-2 Architecture Image](/public/gpt-2.png)

The shared architecture in [slm.py](slm.py) is also mirrored by the training modules in [pretraining/model.py](pretraining/model.py) and [sft/model.py](sft/model.py).

| Setting | Value |
|---|---:|
| Vocabulary size | 50,257 |
| Context window | 128 or 512 tokens |
| Transformer layers | 6 |
| Attention heads | 6 |
| Embedding size | 384 |
| MLP hidden size | 1,536 |
| Dropout | 0.1 |
| Bias in linear and normalization layers | Enabled |

The model has approximately **30 million trainable parameters**.

Each transformer block uses:

- Causal multi-head self-attention
- Residual connections
- Pre-attention layer normalization
- A GELU feed-forward network
- Pre-MLP layer normalization
- Residual and attention dropout

The model uses learned positional embeddings and tied token embedding and language-model head weights.

Generation:

- Samples one token at a time
- Uses multinomial sampling
- Supports temperature scaling
- Supports top-k filtering with `top_k=50`
- Truncates context to the final 128 or 512 tokens, depending on the selected checkpoint
- Checks for and stops at the GPT-2 end-of-text token for fine-tuned checkpoint output

The UI provides temperature values of `0.2`, `0.8`, `1.0`, and `1.5`, output lengths of `64`, `128`, `256`, and `512` tokens, and a checkpoint selector for 128-token and 512-token pretraining and fine-tuned models.

---

## Data

### Pretraining Graph - 128
![Pretraining Graph](/result/training_validation_plot.png)

### Pretraining Data

The pretraining pipeline uses Hugging Face's `roneneldan/TinyStories` dataset.

- Stories are encoded with the GPT-2 tokenizer.
- Special tokens are excluded by `encode_ordinary`.
- The dataset is concatenated into continuous token streams.
- Training and validation token streams are saved as memory-mapped 16-bit NumPy arrays:
  - `train.bin`
  - `validation.bin`
- Training batches use random 128-token windows.

Data preparation is implemented in [pretraining/data.py](pretraining/data.py).

### Supervised Fine-Tuning Graph - 512
![Instruction Finetuning Graph](result/sft-512.png)

### Supervised Fine-Tuning Data


The fine-tuning pipeline uses `0rn0/tinystories-instruct-balanced` from Hugging Face.

Each example consists of:

- `instruction`: the natural-language prompt
- `response`: the expected story

Fine-tuning preparation:

- Tokenizes instruction and response separately
- Adds the GPT-2 end-of-text token after the response
- Concatenates prompt and response tokens
- Masks prompt tokens with `-1`
- Keeps only 128 context tokens plus the next-token target
- Uses `-1` as the ignored label for prompts and padding

Data preparation and batching are implemented in [sft/data.py](sft/data.py).

---

## Training

The repository includes both executable Python modules and Jupyter notebooks:

- [notebooks/slm.ipynb](notebooks/slm.ipynb): pretraining experiment
- [notebooks/sft.ipynb](notebooks/sft.ipynb): instruction fine-tuning experiment
- [notebooks/slm_512.ipynb](notebooks/slm_512.ipynb): 512-token-context pretraining experiment
- [notebooks/sft_512.ipynb](notebooks/sft_512.ipynb): 512-token-context instruction fine-tuning experiment
- [utils.py](utils.py): model validation, loading, caching, and synchronous generation helpers
- [pretraining/train.py](pretraining/train.py): pretraining script
- [pretraining/model.py](pretraining/model.py): pretraining model implementation
- [pretraining/data.py](pretraining/data.py): pretraining dataset preparation
- [sft/train.py](sft/train.py): fine-tuning script
- [sft/model.py](sft/model.py): fine-tuning model loader and architecture
- [sft/data.py](sft/data.py): fine-tuning dataset preparation

### Pretraining Configuration

The pretraining configuration in [pretraining/train.py](pretraining/train.py) uses:

| Setting | Value |
|---|---:|
| Learning rate | `1e-4` |
| Maximum iterations | 20,000 |
| Warmup steps | 1,000 |
| Minimum learning rate | `5e-4` |
| Evaluation interval | Every 500 iterations |
| Evaluation iterations | 500 |
| Batch size | 32 |
| Gradient accumulation steps | 32 |
| Maximum gradient norm | 0.5 |
| AdamW betas | `(0.9, 0.95)` |
| Weight decay | 0.1 |
| Adam epsilon | `1e-9` |

The training loop:

1. Samples training batches from `train.bin`.
2. Moves them to CPU or CUDA.
3. Uses CUDA autocasting when a compatible GPU is available.
4. Accumulates gradients across 32 steps.
5. Clips gradients.
6. Updates parameters with AdamW.
7. Applies linear warmup followed by cosine decay.
8. Evaluates train and validation loss every 500 iterations.
9. Saves the lowest-validation-loss checkpoint to `best_model_params.pt`.

The pretraining loss plot is represented by `result/training_validation_plot.png`.


### Instruction Fine-Tuning Configuration

The fine-tuning configuration in [sft/train.py](sft/train.py) uses:

| Setting | Value |
|---|---:|
| Learning rate | `2e-5` |
| Epochs | 3 |
| Batch size | 16 |
| Gradient accumulation steps | 4 |
| Maximum gradient norm | 1.0 |
| AdamW betas | `(0.9, 0.95)` |
| Weight decay | 0.01 |
| Scheduler | Cosine annealing |

The fine-tuning loop loads `best_model_params.pt`, trains only response tokens, evaluates validation loss, and saves:

- `best_sft_model.pt`: checkpoint with the lowest validation loss
- `last_sft_model.pt`: checkpoint from the final training epoch

The loss is masked with `ignore_index=-1`, preventing prompt and padding tokens from influencing optimization.

---

## Environment Setup

### Requirements

- Python `>=3.11`
- PyTorch
- Hugging Face Datasets
- `tiktoken`
- Chainlit
- NumPy
- Matplotlib
- tqdm
- A CUDA GPU is recommended for training but not required

The project also includes `pyproject.toml`, `uv.lock`, and `requirements.txt`.

### Option 1: uv

From the project root:

```bash
uv sync
uv run python --version
```

### Option 2: pip and venv

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Chainlit Environment

Create or update `.env` with a unique Chainlit authentication secret:

```dotenv
CHAINLIT_AUTH_SECRET=replace-with-a-long-random-secret
```

Do not reuse the example secret or commit a real secret to source control.

---

## Running the Project

All commands should be run from the repository root.

Initialize or reset the optional standalone database schemas:

```bash
python db.py
python sft_db.py
```

Launch the pretrained app:

```bash
chainlit run app.py -w
```

Launch the fine-tuned app:

```bash
chainlit run sft_app.py -w
```

The app automatically uses CUDA when available and otherwise falls back to CPU.

---

## Training from Scratch

Start Jupyter:

```bash
jupyter notebook
```

Open `notebooks/slm.ipynb` and `notebooks/slm_512.ipynb` for 128- and 512-token pretraining experiments. Use `notebooks/sft.ipynb` and `notebooks/sft_512.ipynb` for the corresponding instruction fine-tuning experiments. The notebooks document and execute the workflow interactively.

The Python training scripts are organized for modular use. Note that `pretraining/data.py` and `pretraining/train.py` currently contain cross-import dependencies and should be executed with the repository root on `sys.path`; the notebooks provide a complete, tested interactive workflow.

---

## Repository Structure

```text
Small Language Model/
|-- app.py                    # Pretrained-model Chainlit app
|-- sft_app.py                # Fine-tuned-model Chainlit app
|-- main.py                   # Minimal project entry/demo script
|-- slm.py                    # Shared inference GPT architecture/configuration
|-- utils.py                  # Checkpoint loading, model caching, and generation
|-- db.py                     # Creates the pretrained app SQLite schema
|-- sft_db.py                 # Creates the fine-tuned app SQLite schema
|-- pretraining/
|   |-- data.py               # TinyStories download/tokenization/binary data
|   |-- model.py              # GPT model implementation
|   `-- train.py              # Pretraining configuration and loop
|-- sft/
|   |-- data.py               # Instruction dataset and DataLoaders
|   |-- model.py              # GPT model and pretrained checkpoint loader
|   `-- train.py              # Supervised fine-tuning loop
|-- notebooks/
|   |-- slm.ipynb             # Pretraining notebook
|   |-- sft.ipynb             # Instruction fine-tuning notebook
|   |-- slm_512.ipynb         # 512-token pretraining notebook
|   `-- sft_512.ipynb         # 512-token fine-tuning notebook
|-- public/                   # Chainlit logos, starter icons, CSS, and theme
|-- result/
|   |-- training_validation_plot.png
|   `-- sft-512.png
|-- pretrain-128.pt           # 128-token pretrained checkpoint
|-- sft-128.pt                # 128-token fine-tuned checkpoint
|-- pretrain-512.pt           # 512-token pretrained checkpoint
|-- sft-512.pt                # 512-token fine-tuned checkpoint
|-- chainlit.db               # Pretrained app chat database
|-- chainlit_sft.db           # Fine-tuned app chat database
|-- train.bin                 # Pretraining token stream
|-- validation.bin            # Validation token stream
|-- pyproject.toml            # uv/project metadata and dependencies
|-- requirements.txt          # pip dependencies
|-- uv.lock                   # Locked uv dependency versions
|-- chainlit.md               # Chainlit welcome message
`-- README.md
```

---

## Chat Persistence

Both applications use a custom `SQLAlchemyDataLayer` on SQLite.

- Pretrained app database: `chainlit.db`
- Fine-tuned app database: `chainlit_sft.db`
- [db.py](db.py) initializes the pretrained schema.
- [sft_db.py](sft_db.py) initializes the fine-tuned schema.

The databases store users, chat threads, steps, elements, and feedback. A custom adapter serializes `modes` dictionaries as JSON before database writes and restores them when resuming threads.

On chat start:

- Message history is reset.
- Temperature and token-limit selectors are initialized.

On chat resume:

- Existing user and assistant steps are reconstructed into session history.
- UI generation modes are restored.

---

## Performance and Reproducibility

- A CUDA-capable GPU with mixed-precision support can significantly reduce pretraining time.
- Float16 training is enabled only for CUDA GPUs that do not support bfloat16.
- Bfloat16 is selected on supported CUDA GPUs.
- CPU runs use the default floating-point context.
- Random data sharding and sampling require a deterministic seed if exact reruns are needed.
- Add explicit `torch.manual_seed` calls before training if reproducible outputs are required.
- The saved checkpoints should be loaded with the same GPT configuration used during training:
  - 50,257 vocabulary entries
  - 128- or 512-token context, depending on the selected checkpoint
  - 6 layers
  - 6 heads
  - 384 embedding dimensions

---

## Security and Production Notes

- The app uses a local demo password dictionary and should not be exposed publicly with the included credentials.
- `.env` and authentication secrets must not be committed.
- `.gitignore` excludes model files, datasets, SQLite databases, virtual environments, and `.env`.
- Add rate limiting, input limits, moderation, and resource controls before public deployment.
- Set a bounded timeout and stronger generation limits for hosted use.
- Consider replacing SQLite persistence with a managed database if multiple application workers are required.

---

## Limitations

- The context window is limited to 128 or 512 GPT-2 tokens, depending on the selected checkpoint.
- Story quality depends on the TinyStories dataset and checkpoint quality.
- Sampling can produce inconsistent or repetitive text.
- The fine-tuning dataset and model are intended primarily for simple children's stories.
- Conversation history is stored in the session and replayed as prompt context only in the UI implementation; the current generation call does not append all history to the model prompt.
- The demo authentication system is intended for local demonstration only.