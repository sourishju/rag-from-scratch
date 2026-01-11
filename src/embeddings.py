import torch
from transformers import DPRContextEncoder, DPRContextEncoderTokenizer
from .config import DEVICE, MAX_LENGTH

def load_context_encoder():
    tokenizer = DPRContextEncoderTokenizer.from_pretrained(
        "facebook/dpr-ctx_encoder-single-nq-base"
    )
    model = DPRContextEncoder.from_pretrained(
        "facebook/dpr-ctx_encoder-single-nq-base"
    ).to(DEVICE)
    model.eval()
    return tokenizer, model

def encode_contexts(texts, tokenizer, model, batch_size=16):
    embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
            outputs = model(**inputs)
            embeddings.append(outputs.pooler_output.cpu())

    return torch.cat(embeddings).numpy()
