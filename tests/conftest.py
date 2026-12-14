"""Test-wide settings: keep the Groq usage diagnostics (ml/llm_usage.py) in
memory, so test runs never write to the real usage file."""

import os

os.environ["ECHON_LLM_USAGE_FILE"] = ""
