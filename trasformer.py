import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "Dream-org/Dream-v0-Instruct-7B"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

print("Loading 4-bit quantized model...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_4bit=True,
    device_map="auto",
    torch_dtype=torch.bfloat16,
    trust_remote_code=True
)

print("Running a tiny test...")
messages = [
    {"role": "user", "content": "Say one sentence about AI in simple words."}
]

inputs = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt",
    return_dict=True,
    add_generation_prompt=True
).to("cuda")

# SMALL output to avoid VRAM issues
output = model.generate(
    inputs["input_ids"],
    max_new_tokens=40,
    temperature=0.3
)

print("\n==================== OUTPUT ====================")
print(tokenizer.decode(output[0], skip_special_tokens=True))
