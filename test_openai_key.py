import os
from dotenv import load_dotenv
from openai import OpenAI

# Load .env file
load_dotenv()

# Get API key
api_key = os.getenv("OPENAI_API_KEY")

# Initialize client
client = OpenAI(api_key=api_key)

# Simple request
response = client.responses.create(
    model="gpt-4o",
    input="Write one short sentence about AI."
)

print(response.output_text)