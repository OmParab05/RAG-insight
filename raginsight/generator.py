"""Answer generation via a local Ollama model. The exact prompt is returned so it can be logged in the trace."""
import os

import requests

PROMPT_TEMPLATE = """You are a question-answering assistant. Answer the question using ONLY the context below.
If the context does not contain the answer, reply exactly: "I don't know based on the provided context."

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['rank']}] {c['text']}" for c in chunks)
    return PROMPT_TEMPLATE.format(context=context, question=question)


def _ollama_url() -> str:
    """Read OLLAMA_HOST and normalise it: '0.0.0.0' or '127.0.0.1:11434' both become a valid URL."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    host = host.replace("0.0.0.0", "localhost")
    if host.count(":") == 1:          # no port given
        host += ":11434"
    return host


def _ollama_generate(prompt: str, cfg) -> str:
    url = _ollama_url()
    try:
        r = requests.post(
            f"{url}/api/generate",
            json={"model": cfg.llm_model, "prompt": prompt, "stream": False,
                  "options": {"temperature": cfg.temperature}},
            timeout=300,
        )
    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {url}. Start it with 'ollama serve' "
            f"(or 'sudo systemctl start ollama') and try again."
        ) from None

    if r.status_code == 404:
        raise RuntimeError(
            f"Ollama has no model named '{cfg.llm_model}'. Run 'ollama list' and set "
            f"llm_model in raginsight/config.py to one of the listed names, "
            f"or pass --llm_model <name>."
        )
    r.raise_for_status()
    return r.json()["response"].strip()


def generate(question: str, chunks: list[dict], cfg) -> tuple[str, str]:
    """Return (prompt, answer). Providers: 'ollama' (default) or 'none' (retrieval only)."""
    prompt = build_prompt(question, chunks)

    if cfg.llm_provider == "none":
        return prompt, "[generation skipped]"
    if cfg.llm_provider == "ollama":
        return prompt, _ollama_generate(prompt, cfg)

    raise ValueError(f"Unknown llm_provider: '{cfg.llm_provider}'. Use 'ollama' or 'none'.")