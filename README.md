
# Day 7 - Embeddings & Vector Search

## Project Overview

Built a semantic search system that retrieves relevant IT support FAQs based on meaning rather than exact keyword matching.

The system uses Sentence Transformers to generate text embeddings and Qdrant as the vector database.

## Features

- Created a dataset containing 50 IT support FAQs.
- Generated 384-dimensional embeddings using all-MiniLM-L6-v2.
- Stored FAQ embeddings in Qdrant.
- Implemented semantic search to retrieve the top 3 matching FAQs.
- Prepared 10 test queries with expected FAQ IDs.
- Evaluated search performance using Hit Rate@3.

## Technologies Used

- Python
- Sentence Transformers
- Qdrant
- NumPy
- JSON

## Project Structure

- data/faqs.json - Original FAQ dataset
- embed.py - Generates FAQ embeddings
- store.py - Stores embeddings in Qdrant
- search.py - Performs semantic search
- test_queries.json - Evaluation queries
- evaluate.py - Calculates Hit Rate@3

## How to Run

Install dependencies:

```bash
uv pip install sentence-transformers qdrant-client numpy
```

Generate embeddings:

```bash
python embed.py
```

Store embeddings:

```bash
python store.py
```

Run semantic search:

```bash
python search.py
```

Evaluate the system:

```bash
python evaluate.py
```

## Evaluation

Total FAQs: 50

Embedding Dimensions: 384

Test Queries: 10

Top Results Retrieved: 3

Hit Rate@3: 100.00%%

## Learning Outcomes

- Understood text embeddings and semantic similarity.
- Learned how cosine similarity helps compare vectors.
- Worked with a vector database using Qdrant.
- Implemented top-k semantic search.
- Evaluated retrieval performance using Hit Rate@3.

## Day 7 Submission

Completed the Embeddings and Vector Search task as part of the Agentic AI Internship.

Implemented semantic FAQ search using Sentence Transformers and Qdrant, with retrieval performance evaluated using Hit Rate@3.
