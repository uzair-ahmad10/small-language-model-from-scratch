import torch
from slm import GPT, config

device = "cuda" if torch.cuda.is_available() else "cpu"

def get_model(MODEL_NAME: str)-> GPT:

    if not MODEL_NAME.endswith(('pt', 'pth')):
        raise FileNotFoundError("Model does not exist.")

    if MODEL_NAME not in ["pretrain-128.pt", "sft-128.pt", "pretrain-512.pt", "sft-512.pt"]:
        raise FileNotFoundError("Model does not exist with this name.")

    if "512" in MODEL_NAME:
        config.block_size = 512 
    else:
        config.block_size = 128

    model = GPT(config)

    model.load_state_dict(torch.load(MODEL_NAME, map_location=device))
    model.to(device)

    return model

cached_model: dict[str, GPT] = {}

def get_cached_model(MODEL_NAME: str) -> GPT:
    """
    Check the model is already loaded or if not it will load model first cache the model. If model is already loaded, just get it from cache.

    Args:
        MODEL_NAME (str): Takes Model Path

    Returns:
        GPT: Returns the GPT Type 
    """

    if not cached_model.get(MODEL_NAME):
        model = get_model(MODEL_NAME)
        model.to(device)
        model.eval()
        cached_model[MODEL_NAME] = model

    return cached_model[MODEL_NAME]


def _run_generate_sync(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
):
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=50,
        )
    return output_ids
    
        

