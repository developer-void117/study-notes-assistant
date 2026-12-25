"""Study Notes Assistant: RAG over course PDFs with cited answers."""

import os

# Quiet ML-library defaults before any of them is imported (they are imported lazily).
# setdefault: an explicit environment variable always wins.
for _name, _value in {
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_VERBOSITY": "error",
    "TRANSFORMERS_VERBOSITY": "error",
    "TOKENIZERS_PARALLELISM": "false",
    "ANONYMIZED_TELEMETRY": "False",  # ChromaDB
}.items():
    os.environ.setdefault(_name, _value)
