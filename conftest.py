"""Pytest root config.

Present so pytest treats this directory as the project root and puts it on
sys.path, making `import app...` work when you run `pytest` from here.

It also PINS the test configuration BEFORE the app is imported. Tests must be
hermetic: deterministic, offline, free. They must never inherit your local .env
(which may point LLM_PROVIDER at the real, paid API) nor hit the network. In
pydantic-settings OS env vars outrank the .env file, so setting them here --
before app.config builds its Settings() -- forces the fake adapters everywhere.
"""
import os

os.environ["LLM_PROVIDER"] = "fake"
os.environ["LLM_MODEL"] = "fake-model"
os.environ["GEOCODER_PROVIDER"] = "fake"