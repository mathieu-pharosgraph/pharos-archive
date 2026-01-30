import os
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Instantiate OpenAI client using new SDK v1.x
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@retry(wait=wait_exponential(min=1, max=10), stop=stop_after_attempt(4))
def call_openai(prompt, model="gpt-4", system_prompt="You are a knowledgeable political analyst.", temperature=0.7, max_tokens=500):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=temperature,
        max_tokens=max_tokens
    )
    return response.choices[0].message.content.strip()

def generate_response(prompt, provider="openai", model="gpt-4"):
    if provider == "openai":
        return call_openai(prompt, model=model)
    else:
        raise NotImplementedError(f"Provider '{provider}' not yet implemented.")
