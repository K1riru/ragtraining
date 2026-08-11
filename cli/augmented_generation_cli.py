import argparse
import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from lib.hybrid_search import HybridSearch


def generate_rag_response(query: str, docs: str) -> str:
    load_dotenv()

    api_key= os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )

    prompt = f"""You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""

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


def generate_summary(query: str, results: str) -> str:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Provide information useful to the query below by synthesizing data from multiple search results in detail.

The goal is to provide comprehensive information so that users know what their options are.
Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.

This should be tailored to Webflyx users. Webflyx is a movie streaming service.

Query: {query}

Search results:
{results}

Provide a comprehensive summary of the search results.

Format your response with one movie per line.
Start each line with the movie title, followed by a colon and its summary.
Do not combine multiple movies into the same paragraph.

Example format:
Jurassic Park: A landmark sci-fi thriller about...
Carnosaur: A horror film about...
A Sound of Thunder: A time-travel story about...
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


def generate_citation_answer(query: str, documents: str) -> str:
    load_dotenv()

    api_key = os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Webflyx, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{documents}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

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


def generate_question_answer(question: str, context: str) -> str:
    load_dotenv()

    api_key= os.environ.get("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    prompt = f"""Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Guidance on types of questions:
- Factual questions: Provide a direct answer
- Analytical questions: Compare and contrast information from the documents
- Opinion-based questions: Acknowledge subjectivity and provide a balanced view

Answer:"""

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





def main() -> None:
    parser = argparse.ArgumentParser(
        description ="Retrieval Augmented Generation CLI"
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    reg_parser = subparsers.add_parser("rag", help="Perform RAG (search + generate answer)")
    reg_parser.add_argument("query",type=str,help="Search query for RAG")

    summarize_parser = subparsers.add_parser("summarize", help="Summarize search results")
    summarize_parser.add_argument("query",type=str,help="Search query")
    summarize_parser.add_argument("--limit",type=int,default=5,help="Number of search results")

    citations_parser = subparsers.add_parser("citations",help="Answer a query with citations")
    citations_parser.add_argument("query",type=str,help="Search query")
    citations_parser.add_argument("--limit",type=int,default=5,help="Number of search results")

    question_parser = subparsers.add_parser("question",help="Answer a question about movies")
    question_parser.add_argument("question",type=str,help="Question to answer")
    question_parser.add_argument("--limit",type=int,default=5,help="Number of search results")


    args= parser.parse_args()

    match args.command:
        case "rag":
            with open("data/movies.json", "r") as f:
                data = json.load(f)

            documents = data["movies"]

            search = HybridSearch(documents)

            results = search.rrf_search(
                args.query,
                k=69,
                limit=5,
            )

            docs = "\n\n".join(
                f"{result['title']}: {result['document']}"
                for result in results
            )

            response = generate_rag_response(
                args.query,
                docs,
            )

            print("Search Results:")
            for result in results:
                print(f"- {result['title']}")

            print("\nRAG Response:")
            print(response)


        case "summarize":
            with open("data/movies.json","r") as f:
                data =json.load(f)

            documents = data["movies"]

            search = HybridSearch(documents)

            results = search.rrf_search(
                args.query,
                k=60,
                limit=args.limit,
            )

            results_text = "\n\n".join(
                f"{result['title']}: {result['document']}"
                for result in results
            )

            summary = generate_summary(
                args.query,
                results_text,
            )

            print("Search Results:")
            for result in results:
                print(f" - {result['title']}")

            print("\nLLM Summary:")
            print(summary)


        case "citations":
            with open("data/movies.json","r") as f:
                data=json.load(f)

            documents=data["movies"]

            search = HybridSearch(documents)

            results = search.rrf_search(
                args.query,
                k=60,
                limit=args.limit,
            )

            citation_documents = "\n\n".join(
                f"[{i}] {result['title']}: {result['document']}"
                for i,result in enumerate(results,start=1)
            )

            answer = generate_citation_answer(
                args.query,
                citation_documents,
            )

            print("Search Results:")
            for result in results:
                print(f" - {result['title']}")

            print("\nLLM Answer:")
            print(answer)


        case "question":
            with open("data/movies.json", "r") as f:
                data = json.load(f)

            documents = data["movies"]

            search = HybridSearch(documents)

            results = search.rrf_search(
                args.question,
                k=60,
                limit=args.limit,
            )

            context = "\n\n".join(
                f"{result['title']}: {result['document']}"
                for result in results
            )

            answer = generate_question_answer(
                args.question,
                context,
            )

            print("Search Results:")
            for result in results:
                print(f" - {result['title']}")

            print("\nAnswer:")
            print(answer)
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()