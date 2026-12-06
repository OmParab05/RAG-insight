"""Generator tests. Use the 'none' provider, so no LLM needs to be running."""
import pytest

from raginsight.config import PipelineConfig
from raginsight.generator import build_prompt, generate

CHUNKS = [
    {"rank": 1, "text": "Mount Everest is 8,849 metres tall."},
    {"rank": 2, "text": "It lies on the border of Nepal and China."},
]


def test_prompt_contains_question_and_ranked_context():
    prompt = build_prompt("How tall is Everest?", CHUNKS)
    assert "How tall is Everest?" in prompt
    assert "[1] Mount Everest is 8,849 metres tall." in prompt
    assert "[2] It lies on the border" in prompt
    assert "ONLY the context" in prompt          # grounding instruction is present


def test_none_provider_skips_llm_but_returns_prompt():
    cfg = PipelineConfig(llm_provider="none")
    prompt, answer = generate("How tall is Everest?", CHUNKS, cfg)
    assert answer == "[generation skipped]"
    assert prompt == build_prompt("How tall is Everest?", CHUNKS)


def test_unknown_provider_raises():
    with pytest.raises(ValueError):
        generate("q", CHUNKS, PipelineConfig(llm_provider="nonsense"))