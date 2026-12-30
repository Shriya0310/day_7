
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Load FAQ dataset
with open("data/faqs.json", "r", encoding="utf-8") as file:
    faqs = json.load(file)

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Extract FAQ questions
questions = [faq["question"] for faq in faqs]

# Generate embeddings
embeddings = model.encode(
    questions,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Save embeddings and FAQ details
np.save("data/faq_embeddings.npy", embeddings)

with open("data/embedded_faqs.json", "w", encoding="utf-8") as file:
    json.dump(faqs, file, indent=4)

print("Total FAQs embedded:", len(embeddings))
print("Embedding dimensions:", embeddings.shape)
print("Embeddings saved successfully!")
