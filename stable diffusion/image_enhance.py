from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
import torch
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Step 1: Base model (SD1.5)
base_model_id = "runwayml/stable-diffusion-v1-5"
#base_model_id = "stablediffusionapi/anything-v5"

pipe_base = StableDiffusionPipeline.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16
).to("cuda")

prompt = """
a boy cover with blood, in his hand holding a sword.
 """
negative_prompt = "low quality, blurry, extra limbs, distorted face, grainy, washed out, watermark, text"

# Generate base image
base_image = pipe_base(
    prompt,
    negative_prompt=negative_prompt,
    guidance_scale=7.5
).images[0]

base_output = "output_base.png"
base_image.save(base_output)
print("Base image saved:", base_output)

# Step 2: Enhance using EpicRealism (img2img)
enhance_model_id = "emilianJR/epiCRealism"
pipe_enhance = StableDiffusionImg2ImgPipeline.from_pretrained(
    enhance_model_id, safety_checker=None,
    torch_dtype=torch.float16
).to("cuda")

# You can tune strength here (0.2-0.7)
denoise_strength = 0.15
guidance = 8.0
prompt = "same characters, same faces, same emotion, same expressions, do not alter identity, enhance details, realistic background, vivid lighting"


negative_prompt = """
low quality, blurry, extra limbs, distorted face, grainy, washed out, watermark, text,
changed face, different face, different character, identity change, different emotions, different expressions
"""

enhanced_image = pipe_enhance(
    prompt=prompt,
    negative_prompt=negative_prompt,
    image=base_image,
    strength=denoise_strength,
    guidance_scale=guidance
).images[0]

enhanced_output = "output_epicrealism.png"
enhanced_image.save(enhanced_output)
print("Enhanced image saved:", enhanced_output)
