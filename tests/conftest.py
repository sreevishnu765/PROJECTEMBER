import os

# Tests drive the voice pipeline with fake audio: never let that leave clips in the real data/voice_log.
os.environ.setdefault("EMBER_VOICE_LEARN", "0")
