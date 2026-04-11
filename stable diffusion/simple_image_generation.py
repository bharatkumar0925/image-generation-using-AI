from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
import torch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(device)
# Choose one model and remaining comment out
#model_id = "runwayml/stable-diffusion-v1-5"
model_id = "emilianJR/epiCRealism"
#model_id = "stabilityai/sdxl-turbo"
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, safety_checker=None)
# pipe = StableDiffusionXLPipeline.from_pretrained(
#     model_id,
#     torch_dtype=torch.float16,
#     use_safetensors=True,    # faster and safe if available
#     variant=None             # let diffusers pick defaults
# )
pipe = pipe.to(device)

prompt = """
   a demon try to hunt human
"""
negative_prompt = "low quality, blurry, extra limbs, distorted face, grainy, washed out, watermark, text"
output_path = 'output.png'
image = pipe(prompt, negative_prompt=negative_prompt, guidance_scale=0.0).images[0]

image.save(output_path)
print("Image saved as output.png")
