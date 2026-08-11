import argparse
from lib.hybrid_search import HybridSearch
import json
import os
import time
import logging

from dotenv import load_dotenv
from openai import OpenAI

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

def enhance_query_spell(query: str) -> str:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content.strip()


def enhance_query_rewrite(query: str) -> str:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content.strip()



def enhance_query_expand(query: str) -> str:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content.strip()


def rerank_document(query: str, doc: dict) -> float:
    load_dotenv()

    api_key= os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt =  f"""Rate how well this movie matches the search query.

Query: "{query}"
Movie: {doc.get("title", "")} - {doc.get("document", "")}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return float(response.choices[0].message.content.strip())

def evaluate_results(query: str, results: list[dict]) -> list[int]:
    load_dotenv()

    api_key=os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    formatted_results = [
        f"{i + 1}. {result['title']}: {result['document']}"
        for i, result in enumerate(results)
    ]

    prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:
Query: "{query}"

Results:
{chr(10).join(formatted_results)}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valis JSON list, nothing else. For example:
[2, 0, 3, 2, 0, 1]"""

    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    content = response.choices[0].message.content.strip()

    return json.loads(content)





def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize",help="Normalize scores using min-max normalization")

    normalize_parser.add_argument("scores", nargs="*", type=float)

    weighted_parser = subparsers.add_parser("weighted-search", help="Perform hybrid weighted search")
    weighted_parser.add_argument("query",type=str)
    weighted_parser.add_argument("--alpha",type=float,default=0.5)
    weighted_parser.add_argument("--limit",type=int,default=5)

    rrf_parser = subparsers.add_parser("rrf-search", help="Perform hybrid search using Reciprocal Rank Fusion")
    rrf_parser.add_argument("query", type=str)
    rrf_parser.add_argument("-k", type=int, default=60)
    rrf_parser.add_argument("--limit", type=int,default=5)
    rrf_parser.add_argument("--enhance",type=str,choices=["spell", "rewrite", "expand"],help="Query enhancement method")
    rrf_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="Re-ranking method")
    rrf_parser.add_argument("--evaluate", action="store_true", help="Evaluate search results using an LLM")







    args = parser.parse_args()

    match args.command:

        case "normalize":
            if not args.scores:
                return

            min_score = min(args.scores)
            max_score = max(args.scores)

            if min_score == max_score:
                normalized_scores = [1.0] * len(args.scores)

            else:
                normalized_scores = [
                    (score - min_score) / (max_score - min_score)
                    for score in args.scores
                ]

            for score in normalized_scores:
                print(f"* {score:.4f}")

        case "weighted-search":

            with open("data/movies.json") as f:
                data = json.load(f)

            documents = data["movies"]


            search = HybridSearch(documents)


            results = search.weighted_search(args.query,alpha=args.alpha,limit=args.limit)

            for i,result in enumerate(results[:args.limit], start=1):
                print(f"{i}. {result['title']}")
                print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
                print(
                    f"  BM25: {result['bm25_score']:.3f}, "
                    f"Semantic: {result['semantic_score']:.3f}"
                )
                print(f"  {result['document'][:100]}...")

        case "rrf-search":
            with open("data/movies.json", "r") as f:
                data =json.load(f)

            documents = data["movies"]

            query = args.query

            logger.debug(f"Original query: {query}")

            if args.enhance == "spell":
                enhanced_query = enhance_query_spell(query)


                print(
                    f"Enhanced query ({args.enhance}): "
                    f"'{query}' -> '{enhanced_query}'\n"
                )

                query = enhanced_query

                logger.debug(f"After enhanced query: {query}")

            elif args.enhance == "rewrite":
                enhanced_query = enhance_query_rewrite(query)

                print(
                    f"Enhanced query ({args.enhance}): "
                    f"'{query}' -> '{enhanced_query}'\n"
                )

                query = enhanced_query

            elif args.enhance == "expand":
                expanded_terms = enhance_query_expand(query)
                enhanced_query = f"{query} {expanded_terms}"

                print(
                    f"Enhanced query ({args.enhance}): "
                    f"'{query}' -> '{enhanced_query}'\n"
                )

                query = enhanced_query

            search = HybridSearch(documents)

            search_limit = args.limit
            if args.rerank_method == "individual":
                search_limit *= 5

            

            results = search.rrf_search(query, k=args.k,limit=search_limit)

            logger.debug(
                f"\nRRF results: {[
                    {
                        'title': result['title'],
                        'rrf_score': result['rrf_score'],
                        'bm25_rank': result['bm25_rank'],
                        'semantic_rank': result['semantic_rank'],
                    }
                    for result in results
                ]}" 
            )   

            if args.rerank_method == "individual":
                print(
                    f"Re-ranking top {args.limit} results using "
                    f"individual method... "
                )

                results = search.rerank_individual(query, results)

            elif args.rerank_method == "batch":
                print(
                    f"Re-ranking top {args.limit} results using batch method..."
                )

                results = search.rerank_batch(query, results)

            elif args.rerank_method == "cross_encoder":
                print(
                    f"Re-ranking top {args.limit} results using "
                    f"cross_encoder method..."
                )

                results = search.rerank_cross_encoder(query, results)

            logger.debug(
                "Final results after re-ranking: %s",
                [
                    {
                        "title": result["title"],
                        "rrf_score": result["rrf_score"],
                    }
                    for result in results
                ],
            )

            for i, result in enumerate(results[:args.limit], start=1):
                print(f"\n{i}. {result['title']}")

                if args.rerank_method == "individual":
                    print(f"  Re-rank Score: {result['rerank_score']:.3f}/10")

                elif args.rerank_method == "batch":
                    print(
                        f"  Re-rank Rank: "
                        f"{result['rerank_rank']}"
                    )

                elif args.rerank_method == "cross_encoder":
                    print(
                        f"   Cross Encoder Score: "
                        f"{result['cross_encoder_score']:.3f}"
                    )
                print(f"  RRF Score: {result['rrf_score']:.3f}")
                print(
                    f"  BM25 Rank: {result['bm25_rank']}, "
                    f"Semantic Rank: {result['semantic_rank']}"
                )

                print(f"  {result['document'][:100]}...")

                if args.evaluate:
                    scores = evaluate_results(query, results[:args.limit])

                    print()

                    for i, (result, score) in enumerate(
                        zip(results[:args.limit], scores),
                        start=1,
                    ):

                        print(f"{i}. {result['title']}: {score}/3")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()