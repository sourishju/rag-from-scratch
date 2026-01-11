import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EMBEDDING_DIM = 768
MAX_LENGTH = 256
RANDOM_SEED = 42
