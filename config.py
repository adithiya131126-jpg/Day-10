import os

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "model")

PROFILE_PATH = os.path.join(BASE_DIR, "profile.json")

MAX_NEW_TOKENS = 200
