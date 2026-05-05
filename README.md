# Constitution of India RAG Application

This repository contains a Retrieval-Augmented Generation (RAG) system built to query and retrieve information exclusively about the Constitution of India. It uses LangChain, Chroma as a vector database, Hugging Face models for embeddings, and Ollama (TinyLlama) for the language model.

## Project Structure

```text
constitution/
├── constitution_of_india.pdf   # Source document
├── ingest.py                   # Script to load PDF, chunk text, and store in vector DB
├── rag.py                      # Main RAG application with an interactive CLI
├── evaluate.py                 # Script to evaluate RAG retrieval performance
├── test_queries.json           # Sample queries for evaluation
├── requirements.txt            # Python dependencies
└── db/                         # Persisted Chroma vector database
```

## Flowchart

The following flowchart describes the data ingestion pipeline and the querying process:

```mermaid
graph TD
    subgraph Ingestion Pipeline
        A[constitution_of_india.pdf] --> B[PyPDFLoader]
        B --> C[RecursiveCharacterTextSplitter<br>chunk_size=500, overlap=100]
        C --> D[HuggingFaceEmbeddings<br>all-MiniLM-L6-v2]
        D --> E[(Chroma Vector DB)]
    end

    subgraph Querying Pipeline (RAG)
        F[User Query] --> G[HuggingFaceEmbeddings]
        G --> H{Similarity Search}
        H -->|k=8 nearest chunks| E
        E --> I[Context Retrieved]
        I --> J[Prompt Construction]
        F --> J
        J --> K[ChatOllama<br>TinyLlama]
        K --> L[Answer to User]
    end
```

## Running Commands

**1. Set up the environment (using the existing `venv`)**
```bash
source venv/bin/activate
```

*(Optional) If you are setting up from scratch:*
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Ingest the Data**
Run this once to process the PDF and create the Chroma database.
```bash
python ingest.py
```

**3. Run the RAG Chatbot**
Starts an interactive command-line loop where you can ask questions.
```bash
python rag.py
```

**4. Evaluate Performance**
Runs the evaluation script against the test queries.
```bash
python evaluate.py
```

## Outputs Generated

When running the `evaluate.py` script to test the retrieval and extraction performance on the provided `test_queries.json`, you will get output similar to the following:

```
📊 Evaluation Results:

{'query': 'What is Article 21?', 'precision': 0.0, 'recall': 0.0, 'f1': 0}
{'query': 'What is Right to Equality?', 'precision': 0.38, 'recall': 3.0, 'f1': 0.67}
{'query': 'What are Fundamental Rights?', 'precision': 0.62, 'recall': 5.0, 'f1': 1.11}

📈 Averages:
Precision: 0.33
Recall:    2.67
F1 Score:  0.59
```
