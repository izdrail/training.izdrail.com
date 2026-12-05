"""HF training worker for Visual AI Fine-Tuning Studio.

A standalone process that speaks a versioned JSON-lines protocol over
stdin/stdout with the Rust orchestrator. Heavy ML dependencies (torch,
transformers, peft) are imported lazily so protocol handling, dataset
validation and estimation work without them.
"""

__version__ = "0.1.0"
PROTOCOL_VERSION = 1
