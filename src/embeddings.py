from langchain_huggingface import HuggingFaceEmbeddings

from src.config import DEVICE


EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"


def load_embeddings_model(device: str = DEVICE) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
