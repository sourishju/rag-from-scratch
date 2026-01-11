from src.data_loader import download_data, read_and_split_text
from src.embeddings import load_context_encoder, encode_contexts
from src.index import build_faiss_index
from src.retrieval import load_question_encoder, search_relevant_contexts
from src.generation import load_generator, generate_answer
from src.config import DEVICE

DATA_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"
DATA_FILE = "data/companyPolicies.txt"


def main():
    print("Device:", DEVICE)

    # 1. Load data
    download_data(DATA_FILE, DATA_URL)
    paragraphs = read_and_split_text(DATA_FILE)

    print(f"Loaded {len(paragraphs)} document chunks")

    # 2. Encode contexts
    ctx_tokenizer, ctx_encoder = load_context_encoder()
    context_embeddings = encode_contexts(paragraphs, ctx_tokenizer, ctx_encoder)

    print("Context embeddings created")

    # 3. Build FAISS index
    index = build_faiss_index(context_embeddings)
    print("FAISS index built")

    # 4. Load question encoder
    q_tokenizer, q_encoder = load_question_encoder()

    # 5. Load generator
    gen_tokenizer, gen_model = load_generator()

    # 6. Ask question
    question = "What is the mobile phone policy?"

    D, I = search_relevant_contexts(
        question,
        q_tokenizer,
        q_encoder,
        index,
        k=5
    )

    retrieved_contexts = [paragraphs[i] for i in I[0]]

    # 7. Generate answer
    answer = generate_answer(
        question,
        retrieved_contexts,
        gen_tokenizer,
        gen_model
    )

    print("\nQuestion:", question)
    print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()
