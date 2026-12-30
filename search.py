
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to local Qdrant database
client = QdrantClient(path="qdrant_db")

collection_name = "company_faqs"

def semantic_search(query):
    # Convert user query into an embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Search Qdrant for the top 3 similar FAQs
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3
    ).points

    print("\nTop 3 matching FAQs:\n")

    for result in results:
        print("FAQ ID:", result.id)
        print("Question:", result.payload["question"])
        print("Answer:", result.payload["answer"])
        print("Similarity Score:", round(result.score, 4))
        print("-" * 50)


# Take user input
query = input("Enter your question: ")

semantic_search(query)

client.close()
