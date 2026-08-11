import argparse
import json
import re 
from lib.semantic_search import verify_model, embed_text, verify_embeddings, embed_query_text, SemanticSearch, ChunkedSemanticSearch


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")

    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("verify", help="Verify the embedding model")

    embed_parser = subparsers.add_parser("embed_text",help="Generate embedding for a given text")
    embed_parser.add_argument("text", type=str)

    subparsers.add_parser("verify_embeddings", help="Build or load cached movie embeddings")

    query_parser = subparsers.add_parser("embed_query", help="Generate embedding for a search query")
    query_parser.add_argument("query", type=str)

    search_parser = subparsers.add_parser("search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str)

    search_parser.add_argument("--limit", type=int, default=5)

    chunk_parser = subparsers.add_parser("chunk", help="Split text into fixed-size word chunks")
    chunk_parser.add_argument("text", type=str)
    chunk_parser.add_argument("--chunk-size", type=int, default=200)
    chunk_parser.add_argument("--overlap", type=int, default= 0)

    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="Split text into semantic chunks")
    semantic_chunk_parser.add_argument("text", type=str)
    semantic_chunk_parser.add_argument("--max-chunk-size",type=int,default=4)
    semantic_chunk_parser.add_argument("--overlap",type=int,default=0)

    subparsers.add_parser("embed_chunks", help="Generate chunk embeddings")

    chunk_search_parser = subparsers.add_parser("search_chunked", help="Search using chunk embeddings")
    chunk_search_parser.add_argument("query", type=str)
    chunk_search_parser.add_argument("--limit", type=int, default=5)




    

    
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()

        case "embed_text":
            embed_text(args.text)

        case "verify_embeddings":
            verify_embeddings()

        case "embed_query":
            embed_query_text(args.query)

        case "search":
            search = SemanticSearch()

            with open("data/movies.json", "r") as f:
                data = json.load(f)

            documents = data["movies"]

            search.load_or_create_embeddings(documents)

            results = search.search(args.query, args.limit)

            for index, result in enumerate(results, start=1):
                print(
                    f"{index}. {result['title']} "
                    f"(score: {result['score']:.4f})"
                )
                print(f"  {result['description'][:200]}...")
                print()

        case "chunk":
            words = args.text.split()

            print(f"Chunking {len(args.text)} characters")

            step = args.chunk_size - args.overlap
            i = 0
            chunk_num = 1

            while i < len(words):
                chunk = " ".join(words[i:i + args.chunk_size])
                print(f"{chunk_num}. {chunk}")

                chunk_num += 1
                i += step

        case "semantic_chunk":
            sentences = re.split(r"(?<=[.!?])\s+", args.text.strip())

            print(f"Semantically chunking {len(args.text)} characters")

            step = args.max_chunk_size - args.overlap

            if step <= 0:
                raise ValueError("overlap must be smaller than max-chunk-size")

            i =0
            chunk_num = 1

            while i < len(sentences):
                chunk = " ".join(sentences[i:i + args.max_chunk_size])
                print(f"{chunk_num}. {chunk}")

                chunk_num += 1
                i += step

        case "embed_chunks":
            with open("data/movies.json") as f:
                data = json.load(f)

            documents = data["movies"]

            search = ChunkedSemanticSearch()

            embeddings = search.load_or_create_chunk_embeddings(documents)

            print(f"Generated {len(embeddings)} chunked embeddings")

        case "search_chunked":
            with open("data/movies.json") as f:
                data = json.load(f)

            documents = data["movies"]

            search = ChunkedSemanticSearch()

            search.load_or_create_chunk_embeddings(documents)

            results = search.search_chunks(args.query, args.limit)

            for i, result in enumerate(results, start=1):
                print(
                    f"\n{i}. {result['title']} "
                    f"(score: {result['score']:.4f})"
                )

                print(f"  {result['document']}...")


                    
        case _:
            parser.print_help()





if __name__ == "__main__":
    main()