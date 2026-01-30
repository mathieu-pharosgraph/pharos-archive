# src/Fundraising/00_config.py
import os
from dotenv import load_dotenv

def load_config():
    load_dotenv()  # loads .env into process env

    return {
        # Use Responses API; make model configurable.
        "OPENAI_MODEL": os.getenv("OPENAI_MODEL", "gpt-5"),
        # You can set to "gpt-5" (or a reasoning model) when you have access.
        # e.g., export OPENAI_MODEL=gpt-5

        "CANDIDATE_NAME": os.getenv("CANDIDATE_NAME", "Michael Bennet"),
        "CANDIDATE_PARTY": os.getenv("CANDIDATE_PARTY", "Democratic"),
        "RACE_OFFICE": os.getenv("RACE_OFFICE", "Governor"),
        "RACE_STATE": os.getenv("RACE_STATE", "Colorado"),

        # Recency window for web search prompts
        "NEWS_WINDOW_DAYS": int(os.getenv("NEWS_WINDOW_DAYS", "7")),
        # Topic count per cycle
        "MAX_TOPICS": int(os.getenv("MAX_TOPICS", "10")),
    }
