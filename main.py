
"""
This script demonstrates how to interact with the Ollama API to generate text responses.
It sends a prompt about microservices architecture to the locally running Ollama server
and prints the generated response.
"""

import requests;

url = "http://localhost:11434/api/generate"

payload = {
    "model": "gemma3:270m",
    "prompt": "Explain microservices architecture",
    "stream": False
}
try:
    response = requests.post(url, json=payload)
    response.raise_for_status()
    print(response.json()["response"])
except requests.RequestException as e:
    print(f"Error: {e}")