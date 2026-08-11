import os
import time
import json

from dotenv import load_dotenv
from openai import OpenAI
from keyword_search_cli import InvertedIndex
from lib.semantic_search import ChunkedSemanticSearch
from sentence_transformers import CrossEncoder

def hybrid_score(bm25_score, semantic_score, alpha):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def rrf_score(rank, k):
    return 1 / (k + rank)

class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists("cache/index.pkl"):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def normalize(self, scores):
        if not scores:
            return []

        min_score = min(scores)
        max_score = max(scores)

        if min_score == max_score:
            return [1.0] * len(scores)

        return [(score - min_score) / (max_score - min_score) for score in scores]

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        raise NotImplementedError("Weighted hybrid search is not implemented yet.")

    def rrf_search(self, query: str, k: int = 60, limit: int = 5) -> list[dict]:
        bm25_results = self._bm25_search(query, limit * 500)

        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        documents = {}

        for rank, result in enumerate(bm25_results, start=1):
            doc_id = result["id"]

            documents[doc_id] = {
                "document": result,
                "bm25_rank": rank,
                "semantic_rank": None,
                "rrf_score": rrf_score(rank, k),
            }
        
        for rank, result in enumerate(semantic_results, start=1):
            doc_id = result["id"]

            semantic_rrf = rrf_score(rank, k)

            if doc_id not in documents:
                documents[doc_id] = {
                    "document": result,
                    "bm25_rank": None,
                    "semantic_rank": rank,
                    "rrf_score": semantic_rrf,
                }

            else:
                documents[doc_id]["semantic_rank"] = rank
                documents[doc_id]["rrf_score"] += semantic_rrf

        results = []

        for item in documents.values():
            result = item["document"].copy()

            result["rrf_score"] = item["rrf_score"]
            result["bm25_rank"] = item["bm25_rank"]
            result["semantic_rank"] = item["semantic_rank"]

            results.append(result)

        results.sort(key=lambda result: result["rrf_score"], reverse=True)

        return results[:limit]


    def weighted_search(self, query, alpha =0.5, limit=5):
        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)

        bm25_scores = [result["score"] for result in bm25_results]
        semantic_scores = [result["score"] for result in semantic_results]

        normalized_bm25 = self.normalize(bm25_scores)
        normalized_semantic = self.normalize(semantic_scores)

        documents = {}

        for result, score in zip(bm25_results, normalized_bm25):
            doc_id = result["id"]

            documents[doc_id] = {
                "document": result,
                "bm25_score": score,
                "semantic_score": 0.0
            }

        for result, score in zip(semantic_results, normalized_semantic):
            doc_id = result["id"]

            if doc_id not in documents:
                documents[doc_id] = {
                    "document": result,
                    "bm25_score": 0.0,
                    "semantic_score": score,
                }
            else:
                documents[doc_id]["semantic_score"] = score

        results = []

        for item in documents.values():
            hybrid = hybrid_score(
                item["bm25_score"],
                item["semantic_score"],
                alpha,
            )

            result = item["document"].copy()
            result["hybrid_score"]=hybrid
            result["bm25_score"] =item["bm25_score"]
            result["semantic_score"] = item["semantic_score"]

            results.append(result)

        results.sort(
            key=lambda result: result["hybrid_score"],
            reverse=True,
        )

        return results

    def rerank_individual(self, query: str, results: list[dict]) -> list[dict]:

        load_dotenv()
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        reranked_results = []

        for i, doc in enumerate(results):
            print(f"Scoring {i + 1}/{len(results)}: {doc['title']}")

            prompt = f"""Rate how well this movie matches the search query.

    Query: "{query}"
    Movie: {doc.get("title", "")} - {doc.get("document", "")}

    Consider:
    - Direct relevance to query
    - User intent (what they're looking for)
    - Content appropriateness

    Rate 0-10 (10 = perfect match).
    Output ONLY the number in your response, no other text or explanation.

    Score:"""

            score = 0.0

            for attempt in range(3):
                try:
                    response = client.chat.completions.create(
                        model="openrouter/free",
                        messages=[
                            {
                                "role": "user",
                                "content": prompt,
                            }
                        ],
                    )

                    score_text = response.choices[0].message.content.strip()
                    score = float(score_text)

                    if 0 <= score <= 10:
                        break

                    score = 0.0

                except Exception as e:
                    print(f"Attempt {attempt + 1} failed: {e}")

                    if attempt < 2:
                        time.sleep(3)

            doc = doc.copy()
            doc["rerank_score"] = score

            reranked_results.append(doc)

            if i < len(results) - 1:
                time.sleep(3)

        reranked_results.sort(
            key=lambda result: result["rerank_score"],
            reverse=True,
        )

        return reranked_results

    def rerank_batch(self, query: str, results: list[dict]) -> list[dict]:
        load_dotenv()

        api_key = os.environ.get("OPENROUTER_API_KEY")

        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )

        doc_list = []

        for doc in results:
            doc_list.append(
                f"ID: {doc['id']}, "
                f"Title: {doc.get('title', '')}, "
                f"Description: {doc.get('document', '')}"
            )

        doc_list_str = "\n".join(doc_list)

        prompt = f"""Rank the movies listed below by relevance to the following search query.

    Query: "{query}"

    Movies:
    {doc_list_str}

    Return the movie IDs in order of relevance, best match first.

    Your response must be a raw JSON array of integers.
    Do not wrap the JSON in Markdown. Do not use a ```json code block.
    Do not include any explanatory text.

    For example:
    [75, 12, 34, 2, 1]

    Ranking:"""

        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        response_text = response.choices[0].message.content.strip()

        ranked_ids = json.loads(response_text)

        rank_map = {
            movie_id: rank
            for rank, movie_id in enumerate(ranked_ids, start=1)
        }

        reranked_results = []

        for result in results:
            result = result.copy()

            result["rerank_rank"] = rank_map.get(
                result["id"],
                len(ranked_ids) + 1,
            )

            reranked_results.append(result)

        reranked_results.sort(
            key=lambda result: result["rerank_rank"]
        )

        return reranked_results


    def rerank_cross_encoder(self, query: str, results: list[dict]) -> list[dict]:
        pairs = []

        for doc in results:
            pairs.append(
                [
                    query,
                    f"{doc.get('title', '')} - {doc.get('document', '')}"
                ]
            )

        cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")

        scores = cross_encoder.predict(pairs)

        reranked_results = []

        for doc, score in zip(results, scores):
            result = doc.copy()
            result["cross_encoder_score"] = float(score)
            reranked_results.append(result)

        reranked_results.sort(
            key=lambda result: result["cross_encoder_score"],
            reverse=True
        )

        return reranked_results
