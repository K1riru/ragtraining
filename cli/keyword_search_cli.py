import argparse
import json
import string
from nltk.stem import PorterStemmer
import pickle
import os
from collections import Counter
import math


BM25_K1 = 1.5 
BM25_B = 0.75
stemmer = PorterStemmer()
translator = str.maketrans("", "", string.punctuation)


with open("data/stopwords.txt", "r") as f:
    stopwords = f.read().splitlines()

             
stopwords = [
    word.translate(translator).lower()
    for word in stopwords
]  


def tokenize_text(text):
    tokens = text.translate(translator).lower().split()

    tokens = [
        token
        for token in tokens
        if token not in stopwords
    ]

    tokens = [
        stemmer.stem(token)
        for token in tokens
    ]

    return tokens

def tokenize_term(term):
    tokens = tokenize_text(term)

    if len(tokens) != 1:
        raise Exception("Expected exactly one token")

    return tokens[0]

def load_movies():
    with open("data/movies.json", "r") as f:
        data = json.load(f)

    return data["movies"]

def bm25_idf_command(term):
    index = InvertedIndex()

    index.load()

    token = tokenize_term(term)

    return index.get_bm25_idf(token)

def bm25_tf_command(doc_id, term, k1=BM25_K1, b=BM25_B):
    index = InvertedIndex()
    
    index.load()

    token = tokenize_term(term)

    return index.get_bm25_tf(doc_id, token, k1, b)




class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.doc_lengths_path = os.path.join("cache/", "doc_lengths.pkl",)


    def __add_document(self, doc_id, text):

        tokens = tokenize_text(text)

        self.doc_lengths[doc_id] = len(tokens)

        self.term_frequencies[doc_id] = Counter()


        for token in tokens:
            if token not in self.index:
                self.index[token] = set()

            self.index[token].add(doc_id)

            self.term_frequencies[doc_id][token] += 1



    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0

        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def build(self):
        movies = load_movies()

        for movie in movies:
            self.docmap[movie["id"]] = movie

            text = f"{movie['title']} {movie['description']}"

            self.__add_document(movie["id"], text)


    def save(self):
        os.makedirs("cache", exist_ok=True)


        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)

        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)

        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        with open("cache/index.pkl", "rb") as f:
            self.index = pickle.load(f)

        with open("cache/docmap.pkl", "rb") as f:
            self.docmap = pickle.load(f)

        with open("cache/term_frequencies.pkl", "rb") as f:
            self.term_frequencies = pickle.load(f)

        with open(self.doc_lengths_path, "rb") as f:
            self.doc_lengths = pickle.load(f)


    def get_documents(self, token):
        return sorted(self.index.get(token,[]))

    def get_tf(self, doc_id, term):
        return self.term_frequencies.get(doc_id, {}).get(term, 0)

    def get_idf(self, term):
        total_documents = len(self.docmap)

        document_frequency = len(self.index.get(term, []))

        if document_frequency == 0:
            return 0

        return math.log((total_documents +1) / (document_frequency +1))

    def get_tfidf(self, doc_id, term):
        tf = self.get_tf(doc_id, term)
        idf = self.get_idf(term)

        return tf * idf


    def get_bm25_idf(self, term: str) -> float:
        total_documents = len(self.docmap)

        document_frequency = len(self.index.get(term, []))


        return math.log(((total_documents - document_frequency + 0.5) / (document_frequency +0.5)) + 1)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b= BM25_B,):
        tf = self.get_tf(doc_id, term)

        doc_length = self.doc_lengths.get(doc_id, 0)
        avg_doc_length = self.__get_avg_doc_length()

        if avg_doc_length == 0:
            return 0.0

        length_norm = 1 - b + b * (doc_length / avg_doc_length)

        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id, term):
        bm25_tf = self.get_bm25_tf(doc_id, term)
        bm25_idf = self.get_bm25_idf(term)

        return bm25_tf * bm25_idf

    def bm25_search(self, query, limit=5):
        query_tokens = tokenize_text(query)

        scores = {}

        for doc_id in self.docmap.keys():
            total_score = 0.0

            for term in query_tokens:
                total_score += self.bm25(doc_id, term)

            scores[doc_id] = total_score

        ranked = sorted(scores.items(), key=lambda item : item[1], reverse = True,)

        results = []

        for doc_id,score in ranked[:limit]:
            movie = self.docmap[doc_id]

            results.append(
                {
                    "id": doc_id,
                    "title": movie["title"],
                    "document": movie["description"],
                    "score": score,
                }
            )

        return results





def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    search_parser = subparsers.add_parser("search", help="Search movies using keywords")
    search_parser.add_argument("query", type=str, help="Search query")
    
    build_parser = subparsers.add_parser("build",help="Build the inverted index")

    tf_parser = subparsers.add_parser("tf", help="Get term frequency")
    tf_parser.add_argument("doc_id", type=int)
    tf_parser.add_argument("term", type=str)

    idf_parser = subparsers.add_parser("idf", help="Calculate inverse document frequency")
    idf_parser.add_argument("term", type=str)

    tfidf_parser = subparsers.add_parser("tfidf", help="Calculate TF-IDF score")
    tfidf_parser.add_argument("doc_id", type=int)
    tfidf_parser.add_argument("term",type=str)

    bm25_idf_parser = subparsers.add_parser("bm25idf", help="Get BM25 IDF score for a given term")
    bm25_idf_parser.add_argument("term", type=str, help="Term to get BM25 IDF score for")

    bm25_tf_parser = subparsers.add_parser("bm25tf", help="Get BM25 TF score for a given document ID and term")
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help= "Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs="?", default=BM25_K1, help="Tunable BM25 K1 paramter")
    bm25_tf_parser.add_argument("b", type=float, nargs="?", default=BM25_B, help="Tunable BM25 B parameter")
    
    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring",)
    bm25search_parser.add_argument("query", type=str, help="Search query",)
    bm25search_parser.add_argument("--limit", type=int, nargs="?", default=5, help="Maximum numbers of results",)
    bm25search_parser.set_defaults(func=bm25search_parser)
    args = parser.parse_args()


    match args.command:
        case "search":
            print(f"Searching for: {args.query}")

            index = InvertedIndex()

            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Run the build command first.")
                return

            query_tokens = tokenize_text(args.query)

            results = []

            for token in query_tokens:
                for doc_id in index.get_documents(token):
                    if doc_id not in results:
                        results.append(doc_id)

                    if len(results) == 5:
                        break

                if len(results) == 5:
                    break

            for i, doc_id in enumerate(results, start=1):
                movie = index.docmap[doc_id]
                print(f"{i}. {movie['title']} ({doc_id})")

        case "build":
            index = InvertedIndex()
            index.build()
            index.save()


        case "tf":
            index = InvertedIndex()

            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Run the build command first.")
                return

            term = tokenize_term(args.term)

            print(index.get_tf(args.doc_id, term))

        case "idf":
            index = InvertedIndex()

            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Run the build command first.")
                return

            term = tokenize_term(args.term)

            idf = index.get_idf(term)

            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")


        case "tfidf":
            index = InvertedIndex()

            try:
                index.load()
            except FileNotFoundError:
                print("Index not found. Run the build command first.")
                return

            term = tokenize_term(args.term)

            tf_idf = index.get_tfidf(args.doc_id, term)

            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")


        case "bm25idf":
            bm25idf = bm25_idf_command(args.term)

            print(f"BM25 IDF score of '{args.term}': {bm25idf:.2f}")

        case "bm25tf":
            bm25tf = bm25_tf_command(args.doc_id, args.term, args.k1, args.b)
            print(f"BM25 TF score of '{args.term}' in document '{args.doc_id}': {bm25tf:.2f}")

        case "bm25search":
            index = InvertedIndex()
            index.load()

            results = index.bm25_search(args.query, args.limit)

            for i, (doc_id, score) in enumerate(results, start=1):
                title = index.docmap[doc_id]["title"]

                print(f"{i}. ({doc_id}) {title} - Score: {score:.2f}")

        case _:
            parser.print_help()




if __name__ == "__main__":
    main()