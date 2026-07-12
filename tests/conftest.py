import os
import sys

# Make the repo root importable so `from api.index import app` works
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Tests must never hit real LLM providers: blank the keys before api.index
# reads them at import time.
os.environ["GEMINI_API_KEY"] = ""
os.environ["DEEPSEEK_API_KEY"] = ""
