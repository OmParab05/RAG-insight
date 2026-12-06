"""Pipeline configuration. Every experiment is just a different PipelineConfig."""
import re
from dataclasses import dataclass, asdict


@dataclass
class PipelineConfig:
    # Chunking
    chunker: str = "fixed"          # "fixed" | "sentence"
    chunk_size: int = 200           # words per chunk
    overlap: int = 40               # words (fixed) / sentences (sentence chunker)
    # Embedding + retrieval
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 5
    # Generation
    llm_provider: str = "ollama"    # "ollama" | "anthropic" | "none"
    llm_model: str = "llama3.2:3b"
    temperature: float = 0.0

    def index_name(self) -> str:
        """Vector-store collection name. Only settings that change the index go in it."""
        model = self.embed_model.split("/")[-1]
        raw = f"{self.chunker}_{self.chunk_size}_{self.overlap}_{model}"
        return re.sub(r"[^a-zA-Z0-9_-]", "-", raw)[:63]

    def to_dict(self) -> dict:
        return asdict(self)


def add_config_args(parser):
    """Expose every config field as a CLI flag, e.g. --chunk_size 512 --top_k 3."""
    defaults = PipelineConfig()
    for field, value in defaults.to_dict().items():
        parser.add_argument(f"--{field}", type=type(value), default=value)
    return parser


def config_from_args(args) -> PipelineConfig:
    fields = PipelineConfig().to_dict().keys()
    return PipelineConfig(**{f: getattr(args, f) for f in fields})
