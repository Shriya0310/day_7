
import json
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Qdrant
client = QdrantClient(path="qdrant_db")

collection_name = "company_faqs"

# Load test queries
with open("test_queries.json", "r", encoding="utf-8") as file:
    test_queries = json.load(file)

hits = 0

print("\nHit Rate@3 Evaluation\n")

for test in test_queries:
    query = test["query"]
    expected_id = test["expected_faq_id"]

    # Generate query embedding
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Retrieve top 3 FAQs
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=3
    ).points

    retrieved_ids = [result.id for result in results]

    # Check whether expected FAQ is in top 3
    hit = expected_id in retrieved_ids

    if hit:
        hits += 1

    print("Query:", query)
    print("Expected FAQ ID:", expected_id)
    print("Retrieved FAQ IDs:", retrieved_ids)
    print("Result:", "HIT" if hit else "MISS")
    print("-" * 60)

# Calculate Hit Rate@3
hit_rate = (hits / len(test_queries)) * 100

print("\nFinal Results")
print("Total Queries:", len(test_queries))
print("Successful Hits:", hits)
print("Hit Rate@3:", f"{hit_rate:.2f}%")

client.close()
