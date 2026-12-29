import math

from langchain_ollama import OllamaEmbeddings


def cosine_similarity(vector1, vector2):

    dot_product = sum(a * b for a, b in zip(vector1, vector2))

    magnitude1 = math.sqrt(sum(a * a for a in vector1))

    magnitude2 = math.sqrt(sum(b * b for b in vector2))

    return dot_product / (magnitude1 * magnitude2)


embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url="http://localhost:11434",
)

query = "Why did my payment fail due to low balance?"

documents = [
    "Transaction failed due to insufficient funds",
    "Account balance is not sufficient for payment",
    "FX booking service timed out",
    "Beneficiary account is invalid",
    "Python is a programming language",
]

query_vector = embeddings.embed_query(query)

document_vectors = embeddings.embed_documents(documents)

results = []

for document, vector in zip(documents, document_vectors):

    score = cosine_similarity(
        query_vector,
        vector,
    )

    results.append((document, score))


results.sort(
    key=lambda item: item[1],
    reverse=True,
)

for document, score in results:

    print(f"{score:.4f} : {document}")
