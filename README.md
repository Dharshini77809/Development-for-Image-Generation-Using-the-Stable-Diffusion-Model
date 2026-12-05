## Prototype Development for Image Generation Using the Stable Diffusion Model and Gradio Framework
## AIM:
To design and deploy a prototype application for image generation utilizing the Stable Diffusion model, integrated with the Gradio UI framework for interactive user engagement and evaluation.

### PROBLEM STATEMENT:
To develop an AI-based application that generates images automatically from user-provided text prompts using the Stable Diffusion model. The application should provide a simple and interactive interface using Gradio, allowing users to enter prompts and view the generated images.

## DESIGN STEPS:
STEP 1:Import the required Python libraries such as Gradio, Requests, PIL, and Base64. Load the Hugging Face API key and configure the API URL.
STEP 2:Create a Python function to accept a text prompt from the user. Send the prompt to the Stable Diffusion API and receive the generated image in Base64 format. Decode the image and convert it into a displayable format using PIL.
STEP 3:Create an interactive Gradio interface with a text input box, Submit button, and image output component. Launch the application to generate images based on user prompts.
# PROGRAM
## Name: Priyadharshini S
## Register number: 212225230218
```python
!pip install -q diffusers transformers accelerate torch gradio pillow
```
```python

# EX 07 - Prototype Development for Image Generation
# Using Stable Diffusion Model and Gradio Framework

# -----------------------------------------
# 1. Import Required Libraries
# -----------------------------------------

import torch
import gradio as gr

from diffusers import StableDiffusionPipeline

print("All libraries imported successfully!")
print("Gradio Version:", gr.__version__)

# -----------------------------------------
# 2. Check GPU Availability
# -----------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError(
        "GPU not available! Enable T4 GPU in Colab Runtime settings."
    )

print("GPU Available:", torch.cuda.get_device_name(0))

# -----------------------------------------
# 3. Load Stable Diffusion Model
# -----------------------------------------

model_id = "segmind/tiny-sd"

print("Loading Stable Diffusion Model...")

pipe = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)

pipe = pipe.to("cuda")

print("Stable Diffusion model loaded successfully!")

# -----------------------------------------
# 4. Image Generation Function
# -----------------------------------------

def generate_image(prompt):

    if not prompt or not prompt.strip():
        raise gr.Error("Please enter an image prompt!")

    try:
        result = pipe(
            prompt=prompt,
            num_inference_steps=25,
            guidance_scale=7.5
        )

        image = result.images[0]

        print("Image generated successfully!")

        return image

    except Exception as e:
        raise gr.Error(f"Image generation failed: {str(e)}")

print("Image generation function created successfully!")

# -----------------------------------------
# 5. Test Image Generation
# -----------------------------------------

prompt = (
    "A futuristic smart city at night, "
    "glowing skyscrapers, flying vehicles, "
    "cinematic lighting, highly detailed digital art"
)

result = generate_image(prompt)

display(result)

# -----------------------------------------
# 6. Create Gradio Interface
# -----------------------------------------

demo = gr.Interface(

    fn=generate_image,

    inputs=gr.Textbox(
        label="Create Your Vision",
        placeholder="Enter your creative image prompt...",
        lines=4
    ),

    outputs=gr.Image(
        label="AI Generated Artwork",
        type="pil"
    ),

    title="PIXELVERSE AI - Image Generator",

    description="""
    Explore the power of Generative AI!

    Convert your text descriptions into unique
    digital images using Stable Diffusion.
    """,

    examples=[
        "A futuristic city with flying cars and neon lights",
        "A magical floating island above the clouds",
        "An astronaut exploring a distant planet",
        "A beautiful glass building in a green forest",
        "A mysterious ancient library with glowing books",
        "A cyberpunk street in Tokyo at night"
    ],

    submit_btn="Generate Image",

    clear_btn="Clear Prompt"
)

print("Gradio interface created successfully!")

# -----------------------------------------
# 7. Launch Application
# -----------------------------------------

demo.launch(
    share=True,
    theme=gr.themes.Monochrome()
)

```
## OUTPUT
<img width="1087" height="617" alt="ROBOT" src="https://github.com/user-attachments/assets/9d24aded-2a63-4fd4-ad45-0b9dafb5c2ed" />

# RESULT

Thus, the prototype for AI image generation was successfully developed using the Stable Diffusion model, Hugging Face API, and Gradio framework. The application accepts text prompts from users and generates corresponding AI images. The generated images are displayed through an interactive Gradio interface.
