import torch
import time
from transformers import AutoProcessor, LlavaForConditionalGeneration
from PIL import Image
import os

# --- Configuration ---
model_id = "llava-hf/bakLlava-v1-hf"
device = torch.device("mps")
path_img = "cat_img.jpg" # Assuming this image is still available

# Check if MPS is available
mps_available = torch.backends.mps.is_available()
print(f"Is MPS available? {mps_available}")

if not mps_available:
    device = torch.device("cpu")
    print(f"MPS not available. Falling back to: {device}. Expect very slow results.")

# Start tracking time for the entire script
start_total_time = time.time()

# --- 1. Model Loading ---
start_setup_time = time.time()

# Load the processor (using cache/fallback logic)
try:
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
except Exception:
    print(f"Processor not found locally. Downloading...")
    processor = AutoProcessor.from_pretrained(model_id)

# Load the model (using cache/fallback logic)
try:
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True,
        local_files_only=True
    ).to(device).eval() 
except Exception:
    print(f"Model weights not found locally. Downloading...")
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id, 
        torch_dtype=torch.float16, 
        low_cpu_mem_usage=True
    ).to(device).eval() 

end_setup_time = time.time()
setup_duration = end_setup_time - start_setup_time
print(f"✅ Model loaded successfully and moved to: {model.device}")
print(f"⏱️ Setup Time (Load & Transfer): {setup_duration:.2f} seconds")
print("-" * 30)

# --- 2. Input Prep ---
try:
    image = Image.open(path_img).convert("RGB")
    print(f"Image loaded from: " + path_img)
except FileNotFoundError:
    print(f"🚨 ERROR: Image file not found. Please update '{path_img}'.")
    exit() 

prompt = "USER: <image>\nDescribe the objects in this photo in one sentence. ASSISTANT:"
inputs = processor(text=prompt, images=image, return_tensors="pt").to(device, model.dtype)

# --- 3. Warm-up Run (Crucial for MPS) ---
print("Warming up MPS device (First short run to compile kernels)...")
with torch.no_grad():
    model.generate(**inputs, max_new_tokens=5, do_sample=False)
print("Warm-up complete.")

# --- 4. Measured Inference ---
start_inference_time = time.time() 

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=50,      
        do_sample=False,          
        temperature=0.0, # Consistent output for testing         
        repetition_penalty=1.1,  
    )

end_inference_time = time.time()
inference_duration = end_inference_time - start_inference_time

# --- 5. Decode and Print ---
response = processor.decode(output_ids[0], skip_special_tokens=True)

print("-" * 30)
print("\n--- MODEL'S ANSWER ---")
print(response)
print("----------------------")
print(f"⏱️ Inference Time (Generation of 50 tokens): {inference_duration:.2f} seconds")

# --- 6. Total Time ---
end_total_time = time.time()
total_duration = end_total_time - start_total_time
print(f"🏁 Total Script Execution Time: {total_duration:.2f} seconds")