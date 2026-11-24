import json
import os
import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.step import StepDict
from chainlit.types import ThreadDict
import tiktoken
import torch
from slm import GPT, config


class CustomSQLAlchemyDataLayer(SQLAlchemyDataLayer):
    async def create_step(self, step_dict: StepDict):
        if isinstance(step_dict.get("modes"), dict):
            step_dict["modes"] = json.dumps(step_dict["modes"])
        return await super().create_step(step_dict)

    async def update_step(self, step_dict: StepDict):
        if isinstance(step_dict.get("modes"), dict):
            step_dict["modes"] = json.dumps(step_dict["modes"])
        return await super().update_step(step_dict)

    async def get_thread(self, thread_id: str):
        thread = await super().get_thread(thread_id)
        if thread and "steps" in thread:
            for step in thread["steps"]:
                if isinstance(step.get("modes"), str):
                    try:
                        step["modes"] = json.loads(step["modes"])
                    except Exception:
                        pass
        return thread


# Load the model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = GPT(config)
model.load_state_dict(torch.load("best_sft_model.pt", map_location=device))
model.to(device)
model.eval()

enc = tiktoken.get_encoding("gpt2")


@torch.no_grad()
def generate_token_ids(
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 40,
) -> list[int]:
    model.eval()

    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    generated_ids = output[0, len(prompt_ids) :].tolist()

    if enc.eot_token in generated_ids:
        generated_ids = generated_ids[: generated_ids.index(enc.eot_token)]

    return generated_ids


# Helper to send UI Modes (reused in both start and resume)
async def setup_ui_modes():
    temperature_mode = cl.Mode(
        id="temperature",
        name="Temperature",
        options=[
            cl.ModeOption(id="0.2", name="Temp-0.2", icon="thermometer-snowflake"),
            cl.ModeOption(id="0.8", name="Temp-0.8", icon="sun-snow"),
            cl.ModeOption(id="1.0", name="Temp-1.0", icon="thermometer"),
            cl.ModeOption(id="1.5", name="Temp-1.5", icon="thermometer-sun"),
        ],
    )

    tokens_mode = cl.Mode(
        id="tokens",
        name="Max Tokens",
        options=[
            cl.ModeOption(id="64", name="64 tokens", icon="zap"),
            cl.ModeOption(id="128", name="128 tokens", icon="feather"),
            cl.ModeOption(id="256", name="256 tokens", icon="book-open"),
        ],
    )

    await cl.context.emitter.set_modes([temperature_mode, tokens_mode])


# Data Persistence Layer (SQLite)
@cl.data_layer
def get_data_layer():
    return CustomSQLAlchemyDataLayer(conninfo="sqlite+aiosqlite:///chainlit_sft.db")


# Authentication System
USERS = {
    "admin": {"password": "admin", "role": "admin"},
    "user@example.com": {"password": "password123", "role": "user"},
}


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    user = USERS.get(username)
    if user and user["password"] == password:
        return cl.User(identifier=username, metadata={"role": user["role"]})
    return None


# Story Generation Step
@cl.step(type="tool", name="Generating story")
async def generate_story(
    prompt: str,
    temperature: float,
    max_new_tokens: int = 128,
) -> str:
    with cl.Step(name="Tokenizing", type="tool") as tok_step:
        prompt_ids = enc.encode_ordinary(prompt)
        tok_step.output = f"{len(prompt_ids)} tokens"

    with cl.Step(name="Model forward pass", type="llm") as gen_step:
        generated_ids = generate_token_ids(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        gen_step.output = f"{len(generated_ids)} tokens generated"

    with cl.Step(name="Decoding", type="tool") as dec_step:
        text = enc.decode(generated_ids).strip()
        dec_step.output = (text[:100] + "…") if len(text) > 100 else text

    return text


# Lifecycle Hooks: New Chat & Resume Chat Thread
@cl.on_chat_start
async def chat_start():
    cl.user_session.set("message_history", [])
    await setup_ui_modes()


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    await setup_ui_modes()

    history = []
    for step in thread.get("steps", []):
        if step["type"] == "user_message":
            history.append({"role": "user", "content": step["output"]})
        elif step["type"] == "assistant_message":
            history.append({"role": "assistant", "content": step["output"]})

    cl.user_session.set("message_history", history)


# Message Handler
@cl.on_message
async def on_message(message: cl.Message):
    history = cl.user_session.get("message_history", [])
    history.append({"role": "user", "content": message.content})

    raw_temp = message.modes.get("temperature") if message.modes else None
    raw_tokens = message.modes.get("tokens") if message.modes else None

    temperature = float(raw_temp) if raw_temp is not None else 0.8
    max_new_tokens = int(raw_tokens) if raw_tokens is not None else 128

    generated_text = await generate_story(message.content, temperature, max_new_tokens)

    response = cl.Message(content="", author="StoryBee")
    await response.send()

    chunk_size = 1
    for i in range(0, len(generated_text), chunk_size):
        await response.stream_token(generated_text[i : i + chunk_size])
    await response.update()

    history.append({"role": "assistant", "content": generated_text})
    cl.user_session.set("message_history", history)


# Starters
@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="Story of cat",
            message="Write a story about a cat who loses its way home with happy ending.",
            icon="/public/cat.svg",
        ),
        cl.Starter(
            label="Story of Pumpkin",
            message="Write a short story about a little pumpkin",
            icon="/public/pumpkin.svg",
        ),
        cl.Starter(
            label="Story of Magical Tree",
            message="Write a story about a little boy who finds a magical tree.",
            icon="/public/tree.svg",
        ),
    ]