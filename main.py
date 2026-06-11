import os
from dotenv import load_dotenv 
from huggingface_hub import InferenceClient
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance

# Load environment variables from .env file
load_dotenv()


hf_api_key = os.getenv("HF_API_KEY")
if hf_api_key is None:
    raise ValueError("HF_API_KEY not found in environment variables. Please set it in the .env file.")
os.environ["HF_API_KEY"] = hf_api_key


client = InferenceClient(api_key=os.getenv("HF_API_KEY"))

image = client.text_to_image(
    prompt="A serene lake surrounded by mountains at sunset, photorealistic style",
    model="black-forest-labs/FLUX.1-dev"
)

# Save the generated image
image.save("generated_image.png")