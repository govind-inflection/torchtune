# serve.py
import os
import time
from typing import List, Optional

import torch
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from omegaconf import OmegaConf

# ── import your recipe and data types ───────────────────────────────────────
from molora_generate import MoLoRAInferenceRecipe
from torchtune.data import Role
from torchtune import generation, training, utils, config
# ────────────────────────────────────────────────────────────────────────────

# ── CONFIG ──────────────────────────────────────────────────────────────────
CONFIG_PATH = os.getenv("CONFIG_PATH", "configs/llama3_1/8B_molora_generation.yaml")
# ────────────────────────────────────────────────────────────────────────────

# ── LOAD & SETUP MODEL ──────────────────────────────────────────────────────
cfg    = OmegaConf.load(CONFIG_PATH)
recipe = MoLoRAInferenceRecipe(cfg)
recipe.setup(cfg)

model       = recipe._model
model.eval()
tokenizer   = recipe._tokenizer
device      = next(model.parameters()).device
dtype = training.get_dtype(dtype=cfg.dtype, device=device)
pad_id      = tokenizer.pad_id
stop_tokens = tokenizer.stop_tokens

enable_kv_cache = getattr(cfg, "enable_kv_cache", False)

# SETUP KV‐cache if enabled in cfg
if enable_kv_cache:
    with device:
        model.setup_caches(
            batch_size=1,
            dtype=dtype,
            decoder_max_seq_len=12000,
        )
# ────────────────────────────────────────────────────────────────────────────

# ── FASTAPI SCHEMAS ─────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 40
    max_tokens: int = 8192

class Choice(BaseModel):
    index: int
    message: Message
    finish_reason: str

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[Choice]
    usage: Usage
# ────────────────────────────────────────────────────────────────────────────

app = FastAPI()

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
def chat_completions(
    payload: ChatCompletionRequest,
    authorization: Optional[str] = Header(None),
):
    # 1) RATE‐LIMIT / DELAY if you want (VLLMBaseModel does this internally)
    #    (omitted here—add sleep or timestamp checks if needed)

    # 3) EXTRACT system/user messages
    sys_msg  = next((m.content for m in payload.messages if m.role=="system"), None)
    # We’ll treat the *last* user message as the prompt
    user_msgs = [m.content for m in payload.messages if m.role=="user"]
    if not user_msgs:
        raise HTTPException(status_code=400, detail="No user message provided")
    user_msg = user_msgs[-1]

    # 4) BUILD your recipe’s prompt‐dict
    prompt_dict: dict[Role, str] = {"user": user_msg}
    if sys_msg:
        prompt_dict["system"] = sys_msg

    # 5) TOKENIZE using your recipe
    token_list = recipe.convert_prompt_to_tokens(prompt_dict)
    prompt_tensor = torch.tensor(token_list, dtype=torch.int64, device=device)

    # 7) GENERATE
    try:
        with torch.no_grad():
            generated_tokens, _ = generation.generate(
                model=model,
                prompt=prompt_tensor,
                max_generated_tokens=min(payload.max_tokens, 12000),
                pad_id=pad_id,
                temperature=payload.temperature,
                top_k=payload.top_k,
                stop_tokens=stop_tokens,
                # Note: torchtune.generation.generate doesn’t support top_p currently.
            )

            # 8) DECODE & SLICE OFF the prompt portion
            gen = generated_tokens.tolist()[0]
            new_tokens = gen[len(token_list) :]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
    finally:
        if enable_kv_cache:
            model.reset_caches()

    # 9) BUILD usage metrics
    now             = int(time.time())
    prompt_tokens   = len(token_list)
    completion_tokens = len(new_tokens)
    total_tokens      = prompt_tokens + completion_tokens

    return ChatCompletionResponse(
        id=f"chatcmpl-{now}",
        created=now,
        model=payload.model,
        choices=[
            Choice(
                index=0,
                message=Message(role="assistant", content=text),
                finish_reason="stop",
            )
        ],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )
