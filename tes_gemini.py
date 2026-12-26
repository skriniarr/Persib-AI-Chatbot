import tomllib
from pathlib import Path
from google import genai

with open(".streamlit/secrets.toml", "rb") as file:
    secrets = tomllib.load(file)

client = genai.Client(api_key=secrets["GEMINI_API_KEY"])

response = client.models.generate_content(
    model="gemini-3.8-flash",
    contents="Halo Gemini, perkenalkan dirimu sebagai asisten Persib Bandung."
)

print(response.text)