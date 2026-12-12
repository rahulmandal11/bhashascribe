"""Whisper decoder targets with explicit language/task prefix tokens."""

from typing import Any, Protocol

from bhashascribe_train.data.schema import Task


class TokenizerLike(Protocol):
    # Loose signatures: transformers' tokenizer classes overload these heavily.
    def convert_tokens_to_ids(self, tokens: Any) -> Any: ...

    def encode(self, text: Any, *args: Any, **kwargs: Any) -> Any: ...


def prefix_tokens(language: str, task: Task) -> list[str]:
    return ["<|startoftranscript|>", f"<|{language}|>", f"<|{task}|>", "<|notimestamps|>"]


def encode_labels(tokenizer: TokenizerLike, text: str, language: str, task: Task) -> list[int]:
    """`<|sot|><|lang|><|task|><|notimestamps|> text <|endoftext|>` as token ids.

    Built explicitly instead of via `set_prefix_tokens`, which mutates shared
    tokenizer state and is unsafe across a multi-process `map`.
    """
    special = list(
        tokenizer.convert_tokens_to_ids([*prefix_tokens(language, task), "<|endoftext|>"])
    )
    *head, eot = special
    body = list(tokenizer.encode(text.strip(), add_special_tokens=False))
    return [int(i) for i in (*head, *body, eot)]
