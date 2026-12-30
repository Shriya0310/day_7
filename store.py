
import json
import numpy as np
from qdrant_client import QdrantClient, models

# Load FAQ details
with open("data/embedded_faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

# Load generated embeddings
embeddings = np.load("data/faq_embeddings.npy")

# Create a local Qdrant database
client = QdrantClient(path="qdrant_db")

collection_name = "company_faqs"

# Create collection if it doesn't already exist
if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(
        size=384,
        distance=models.Distance.COSINE
    )
)

# Store FAQ vectors and their details
points = []

for faq, embedding in zip(faqs, embeddings):
    points.append(
        models.PointStruct(
            id=faq["id"],
            vector=embedding.tolist(),
            payload={
                "question": faq["question"],
                "answer": faq["answer"]
            }
        )
    )

client.upsert(
    collection_name=collection_name,
    points=points
)

print("Successfully stored", len(points), "FAQs in Qdrant!")

# Verify collection
info = client.get_collection(collection_name)
print("Total vectors in Qdrant:", info.points_count)

client.close()
