"""Test-wide defaults."""

import os

# Face recognition downloads ~261 MB of models on first use; the face tests
# use fake models instead, and nothing else should start that download.
os.environ.setdefault("STOREGUARD_FACES", "0")
