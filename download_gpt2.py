from transformers import AutoTokenizer, AutoModelForCausalLM

print("Downloading GPT-2 tokenizer...")
AutoTokenizer.from_pretrained("openai-community/gpt2", force_download=True)

print("Downloading GPT-2 model...")
AutoModelForCausalLM.from_pretrained("openai-community/gpt2", force_download=True)

print("GPT-2 download completed successfully")
