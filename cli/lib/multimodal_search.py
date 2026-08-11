from PIL import Image
from sentence_transformers import SentenceTransformer

import json


class MultimodalSearch:
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents

        self.texts = [
            f"{doc['title']}: {doc['description']}"
            for doc in documents
        ]

        self.text_embeddings = self.model.encode(
            self.texts,
            show_progress_bar=True,
        )


    def embed_image(self, image_path):
        image = Image.open(image_path)
        embeddings = self.model.encode([image])
        return embeddings[0]

    def search_with_image(self, image_path):
        image_embedding = self.embed_image(image_path)

        results = []

        for i, text_embedding in enumerate(self.text_embeddings):
            similarity = self.model.similarity(
                image_embedding,
                text_embedding,
            ).item()

            results.append({
                "id": self.documents[i]["id"],
                "title": self.documents[i]["title"],
                "description": self.documents[i]["description"],
                "similarity": similarity,
            })

        results.sort(key=lambda result: result["similarity"],reverse=True)

        return results[:5]




def verify_image_embedding(image_path):
    search = MultimodalSearch([])
    embedding = search.embed_image(image_path)

    print(f"Embedding shape: {embedding.shape[0]} dimensions")

def image_search_command(image_path):
    with open("data/movies.json", "r") as f:
        data = json.load(f)

    documents = data["movies"]

    search = MultimodalSearch(documents)

    return search.search_with_image(image_path)