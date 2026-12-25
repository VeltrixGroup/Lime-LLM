"""Test-wide defaults."""

import os

# Face recognition downloads ~261 MB of models on first use; the face tests
# use fake models instead, and nothing else should start that download.
os.environ.setdefault("STOREGUARD_FACES", "0")

# What a store learns by itself is saved under data/learned; tests keep it
# out of the working tree (each test that needs it sets its own folder).
import tempfile  # noqa: E402

os.environ.setdefault("STOREGUARD_LEARNED_DIR", tempfile.mkdtemp(prefix="sg-learned-"))
