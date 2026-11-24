import os
import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.types import ThreadDict
from chainlit.step import StepDict
import torch
import tiktoken
from slm import GPT, config
import json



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
model.load_state_dict(torch.load("best_model_params.pt", map_location=device))
model.to(device)
model.eval()

enc = tiktoken.get_encoding("gpt2")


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

    token_mode = cl.Mode(
        id="tokens",
        name="Tokens",
        options=[
            cl.ModeOption(id="50", name="50 Tokens", icon="square-stack"),
            cl.ModeOption(id="100", name="100 Tokens", icon="square-stack"),
            cl.ModeOption(id="150", name="150 Tokens", icon="square-stack"),
            cl.ModeOption(id="200", name="200 Tokens", icon="square-stack"),
        ],
    )

    await cl.context.emitter.set_modes([temperature_mode, token_mode])


# Data Persistence Layer (SQLite)
@cl.data_layer
def get_data_layer():
    return CustomSQLAlchemyDataLayer(conninfo="sqlite+aiosqlite:///chainlit.db")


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
async def generate_story(prompt: str, temperature: float, max_new_tokens: int) -> str:
    with cl.Step(name="Tokenizing", type="tool") as tok_step:
        input_ids = (
            torch.tensor(enc.encode_ordinary(prompt), dtype=torch.long)
            .unsqueeze(0)
            .to(device)
        )
        tok_step.output = f"{input_ids.shape[1]} tokens"

    with cl.Step(name="Model forward pass", type="llm") as gen_step:
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=50,
            )
        gen_step.output = f"{output_ids.shape[1]} tokens generated"

    with cl.Step(name="Decoding", type="tool") as dec_step:
        text = enc.decode(output_ids.squeeze().tolist())
        dec_step.output = text[:100] + "…"
    return text


# Lifecycle Hooks: New Chat & Resume Chat Thread
@cl.on_chat_start
async def chat_start():
    cl.user_session.set("message_history", [])
    await setup_ui_modes()


@cl.on_chat_resume
async def on_chat_resume(thread: ThreadDict):
    # Re-initialize the UI mode pickers for the resumed thread
    await setup_ui_modes()

    # Rebuild message_history from saved thread steps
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
            label="Story of little girl named Lily",
            message="One day, a little girl named Lily found a needle in her room.",
            icon="/public/girl.svg",
        ),
        cl.Starter(
            label="Story of Pumpkin",
            message="Once upon a time, there was a pumpkin",
            icon="/public/pumpkin.svg",
        ),
        cl.Starter(
            label="Story of Cherry Tree",
            message="Once upon a time, in a land full of trees, there was a little cherry tree",
            icon="/public/cherry.svg",
        ),
    ]