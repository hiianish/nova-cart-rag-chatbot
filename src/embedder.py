from typing import List

from . import config


class LocalEmbedder:
    def __init__(self, model_name: str = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or config.EMBEDDING_MODEL
        self._model = SentenceTransformer(self.model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=config.EMBED_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True, 
        )
        return vectors.tolist()



def get_embedder(backend: str = "sentence-transformers"):
    return LocalEmbedder()
