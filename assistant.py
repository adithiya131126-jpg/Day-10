import os
import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import config

# Load Profile JSON
with open(config.PROFILE_PATH, "r", encoding="utf-8") as f:
    profile_data = json.load(f)

# Format the profile data into a readable context for the model
profile_str = json.dumps(profile_data, indent=4)

# Load Model and Tokenizer
tokenizer = AutoTokenizer.from_pretrained(config.MODEL_DIR)
use_cuda = torch.cuda.is_available()
load_kwargs = {
    "dtype": torch.float16 if use_cuda else torch.float32,
    "low_cpu_mem_usage": True,
}
if use_cuda:
    load_kwargs["device_map"] = "auto"

model = AutoModelForCausalLM.from_pretrained(
    config.MODEL_DIR,
    **load_kwargs,
)
model.eval()

def generate_answer(question):
    # Inject profile information into the system prompt
    system_instruction = (
        "You are a helpful Personal AI assistant. "
        "You must answer the user's questions about themselves based ONLY on the provided personal profile JSON data. "
        "If the user asks a question whose answer is not in the profile (for example, 'What is my favourite food?'), "
        "honestly reply that this information is not available in the profile.\n\n"
        f"User Profile:\n{profile_str}"
    )
    
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": question}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.inference_mode():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )
    
    # Extract only the newly generated response
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()
