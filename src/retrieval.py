import torch
import faiss
from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
from .config import DEVICE

def load_question_encoder():
    tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(
        "facebook/dpr-question_encoder-single-nq-base"
    )
    model = DPRQuestionEncoder.from_pretrained(
        "facebook/dpr-question_encoder-single-nq-base"
    ).to(DEVICE)
    model.eval()
    return tokenizer, model

def search_relevant_contexts(question, tokenizer, model, index, k=5):
    inputs = tokenizer(question, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        embedding = model(**inputs).pooler_output

    embedding = embedding.cpu().numpy().astype("float32")
    faiss.normalize_L2(embedding)

    return index.search(embedding, k)
