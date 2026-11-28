"""Ask the LLM for JSON, validate it with Pydantic, retry once with the error if it is malformed."""

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm import clean, get_chat_model

T = TypeVar("T", bound=BaseModel)


def _extract_json(text: str) -> str:
    text = clean(text)
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end != -1 else text


def ask_json(prompt: str, schema: type[T], temperature: float = 0.3, retries: int = 1, model_name: str | None = None) -> T:
    model = get_chat_model(temperature, json_mode=True, model_name=model_name)
    messages = [("user", prompt)]
    last_error: Exception | None = None
    for _ in range(retries + 1):
        reply = model.invoke(messages).content
        try:
            return schema.model_validate(json.loads(_extract_json(reply)))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            messages += [("assistant", reply), ("user", f"JSON invalide ({exc}). Renvoie uniquement le JSON corrigé.")]
    raise ValueError(f"The model did not return valid JSON: {last_error}")
