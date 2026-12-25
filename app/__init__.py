"""Study Notes Assistant: RAG over course PDFs with cited answers."""

import os

# Quiet library defaults before any of them is imported.
# setdefault: an explicit environment variable always wins.
for _name, _value in {
    "TOKENIZERS_PARALLELISM": "false",  # chromadb pulls in `tokenizers`
    "ANONYMIZED_TELEMETRY": "False",  # ChromaDB
}.items():
    os.environ.setdefault(_name, _value)
