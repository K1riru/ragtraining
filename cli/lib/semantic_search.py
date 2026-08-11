from sentence_transformers import SentenceTransformer
import numpy as np
import os
import json
import re 


class SemanticSearch:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self, text):
        if not text.strip():
            raise ValueError("Text cannot be empty")

        embeddings = self.model.encode([text])

        return embeddings[0]

    def build_embeddings(self,documents):
        self.documents = documents
        self.document_map = {
            doc["id"]: doc for doc in documents
        }

        movie_strings = [f"{doc['title']}: {doc['description']}" for doc in documents]

        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)

        os.makedirs("cache", exist_ok=True)

        np.save("cache/movie_embeddings.npy",self.embeddings)

        return self.embeddings


    def load_or_create_embeddings(self, documents):
        self.documents = documents
        self.document_map = {
            doc["id"]: doc for doc in documents
        }

        cache_file = "cache/movie_embeddings.npy"

        if os.path.exists(cache_file):
            self.embeddings = np.load(cache_file)

            if len(self.embeddings) == len(documents):
                return self.embeddings

        return self.build_embeddings(documents)


    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call 'load_or_create_embeddings' first.")

        query_embedding = self.generate_embedding(query)

        results = []

        for embedding, document in zip(self.embeddings, self.documents):
            score = cosine_similarity(query_embedding, embedding)

            results.append((score, document))

        results.sort(key=lambda x: x[0], reverse=True)

        top_results = []

        for score, document in results[:limit]:
            top_results.append(
                {
                    "score": score,
                    "title": document["title"],
                    "description": document["description"],
                }
            )

        return top_results


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2"):
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None 

    def build_chunk_embeddings(self, documents):
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}

        all_chunks = []
        chunk_metadata = []

        for movie_idx, doc in enumerate(documents):
            description = doc["description"]

            if not description:
                continue

            chunks = semantic_chunk(description,max_chunk_size=4,overlap=1)

            for chunk_idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)

                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": len(chunks),
                    }
                )
                
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)

        self.chunk_metadata = chunk_metadata

        os.makedirs("cache", exist_ok=True)

        np.save(
            "cache/chunk_embeddings.npy", self.chunk_embeddings
        )

        with open("cache/chunk_metadata.json", "w") as f:
            json.dump(
                {
                    "chunks": chunk_metadata,
                    "total_chunks": len(all_chunks),
                },
                f,
                indent=2,
            )
        return self.chunk_embeddings



    def load_or_create_chunk_embeddings(self, documents):
        self.documents = documents 
        self.document_map = {doc["id"]: doc for doc in documents}

        embedding_file = "cache/chunk_embeddings.npy"
        metadata_file = "cache/chunk_metadata.json"

        if (os.path.exists(embedding_file) and os.path.exists(metadata_file)
        ):
            self.chunk_embeddings = np.load(embedding_file)

            with open(metadata_file) as f:
                metadata = json.load(f)

            self.chunk_metadata = metadata["chunks"]

            return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)


    def search_chunks(self, query: str, limit: int = 10):
        if self.chunk_embeddings is None:
            raise ValueError("No chunk embeddings loaded. Call 'load_or_create_chunk_embeddings' first.")

        query_embedding = self.generate_embedding(query)

        chunk_scores =[]

        for chunk_idx, chunk_embedding in enumerate(self.chunk_embeddings):
            metadata = self.chunk_metadata[chunk_idx]

            score = cosine_similarity(query_embedding, chunk_embedding)

            chunk_scores.append(
                {
                    "chunk_idx": metadata["chunk_idx"],
                    "movie_idx": metadata["movie_idx"],
                    "score": score,
                }
            )

        movie_scores = {}

        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]

            if (
                movie_idx not in movie_scores
                or chunk_score["score"] > movie_scores[movie_idx]["score"]
            ):
                movie_scores[movie_idx] = chunk_score

        sorted_movies = sorted(
            movie_scores.values(),
            key=lambda x: x["score"],
            reverse=True,
        )

        results = []

        for movie_score in sorted_movies[:limit]:
            movie = self.documents[movie_score["movie_idx"]]

            results.append(
                {
                    "id": movie["id"],
                    "title": movie["title"],
                    "document": movie["description"][:100],
                    "score": round(movie_score["score"],4),
                    "metadata": {
                        "chunk_idx": movie_score["chunk_idx"],
                    },
                }
            )
            
        return results

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def embed_text(text):
    semantic_search = SemanticSearch()

    embedding = semantic_search.generate_embedding(text)

    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def embed_query_text(query):
    search = SemanticSearch()

    embedding = search.generate_embedding(query)

    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def verify_model():
    semantic_search = SemanticSearch()

    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")
    

def verify_embeddings():
    search = SemanticSearch()

    with open("data/movies.json", "r") as f:
        data = json.load(f)

    documents = data["movies"]

    embeddings = search.load_or_create_embeddings(documents)

    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def semantic_chunk(
    text: str,
    max_chunk_size: int = 4,
    overlap: int = 1,
) -> list[str]:
    text = text.strip()

    if not text:
        return []


    sentences = re.split(
        r"(?<=[.!?])\s+",
        text,
    )

    if len(sentences) == 1 and not sentences[0].endswith((".", "!", "?")):
        sentences = [text]

    sentences = [sentence.strip() for sentence in sentences]

    sentences = [sentence for sentence in sentences if sentence]

    step = max_chunk_size - overlap

    chunks = []
    i = 0

    while i < len(sentences):
        chunk = " ".join(
            sentences[i:i + max_chunk_size]
        ).strip()

        if chunk:
            chunks.append(chunk)

        if i + max_chunk_size >= len(sentences):
            break

        i += step

    return chunks

