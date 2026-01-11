import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from .config import DEVICE

def load_generator():
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.to(DEVICE)
    model.eval()
    return tokenizer, model

def generate_answer(question, contexts, tokenizer, model):
    prompt = question + " " + " ".join(contexts)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        output = model.generate(
            inputs["input_ids"],
            max_new_tokens=150,
            temperature=0.7,
            top_p=0.9
        )

    return tokenizer.decode(output[0], skip_special_tokens=True)
