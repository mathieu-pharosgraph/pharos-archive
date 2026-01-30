import os
from dotenv import load_dotenv
from pathlib import Path

def load_config():
    # Load from your specific env file location
    env_path = Path(__file__).resolve().parent.parent / "secret.env"
    load_dotenv(env_path)  # Load from your specific path

    return {
        # DeepSeek Configuration
        "DEEPSEEK_API_KEY": os.getenv("DEEPSEEK_API_KEY"),
        "DEEPSEEK_MODEL": os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        
        # Candidate and Race Details
        "CANDIDATE_NAME": os.getenv("CANDIDATE_NAME", "Michael Bennet"),
        "CANDIDATE_PARTY": os.getenv("CANDIDATE_PARTY", "Democratic"),
        "RACE_OFFICE": os.getenv("RACE_OFFICE", "Governor"),
        "RACE_STATE": os.getenv("RACE_STATE", "Colorado"),

        # Recency window for web search prompts
        "NEWS_WINDOW_DAYS": int(os.getenv("NEWS_WINDOW_DAYS", "7")),
        # Topic count per cycle
        "MAX_TOPICS": int(os.getenv("MAX_TOPICS", "10")),
    }