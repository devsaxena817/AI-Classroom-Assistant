import os
import requests

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_URL = "https://api.gemini.com/v1/llm"  # Replace if different

class GeminiLLM:
    def __init__(self, temperature=0):
        self.temperature = temperature

    def run(self, prompt: str):
        headers = {"Authorization": f"Bearer {GEMINI_API_KEY}"}
        payload = {"prompt": prompt, "temperature": self.temperature}
        response = requests.post(GEMINI_API_URL, json=payload, headers=headers)
        if response.status_code == 200:
            return response.json().get("text", "")
        else:
            raise Exception(f"Gemini API error: {response.status_code} - {response.text}")
