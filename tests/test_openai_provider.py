from __future__ import annotations

from dataclasses import dataclass

import pytest

from transitforge.llm.openai_provider import MissingAPIKeyError, OpenAIProvider


@dataclass
class _FakeMessage:
    content: str | None


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeUsage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class _FakeCompletion:
    choices: list
    usage: _FakeUsage


class _FakeCompletionsResource:
    def __init__(self, content: str | None = "ok"):
        self.calls = []
        self._content = content

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeCompletion(
            choices=[_FakeChoice(message=_FakeMessage(content=self._content))],
            usage=_FakeUsage(prompt_tokens=10, completion_tokens=5),
        )


class _FakeChatResource:
    def __init__(self, content: str | None = "ok"):
        self.completions = _FakeCompletionsResource(content=content)


class _FakeOpenAIClient:
    def __init__(self, content: str | None = "ok", **kwargs):
        self.init_kwargs = kwargs
        self.chat = _FakeChatResource(content=content)


def _make_provider(monkeypatch, content: str | None = "ok"):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "transitforge.llm.openai_provider.openai.OpenAI",
        lambda **kwargs: _FakeOpenAIClient(content=content, **kwargs),
    )
    return OpenAIProvider(model="gpt-5.2")


def test_missing_api_key_raises():
    import os

    old = os.environ.pop("OPENAI_API_KEY", None)
    try:
        with pytest.raises(MissingAPIKeyError):
            OpenAIProvider()
    finally:
        if old is not None:
            os.environ["OPENAI_API_KEY"] = old


def test_generate_sends_system_as_first_message(monkeypatch):
    provider = _make_provider(monkeypatch)
    messages = [{"role": "user", "content": "hello"}]

    provider.generate("a system prompt", messages)

    call = provider._client.chat.completions.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "a system prompt"}
    assert call["messages"][1:] == messages
    assert "max_completion_tokens" in call
    assert "max_tokens" not in call


def test_generate_returns_parsed_response(monkeypatch):
    provider = _make_provider(monkeypatch)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.text == "ok"
    assert response.input_tokens == 10
    assert response.output_tokens == 5
    assert response.model == "gpt-5.2"


def test_generate_guards_none_content(monkeypatch):
    provider = _make_provider(monkeypatch, content=None)

    response = provider.generate("system", [{"role": "user", "content": "hi"}])

    assert response.text == ""
