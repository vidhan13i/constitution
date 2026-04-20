from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama

# -------------------------------
# 1. Load Embeddings
# -------------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# 2. Load Vector DB
# -------------------------------
db = Chroma(
    persist_directory="db",
    embedding_function=embedding
)

# -------------------------------
# 3. Load LLM (TinyLlama)
# -------------------------------
llm = ChatOllama(model="tinyllama")

# -------------------------------
# 4. Ask Function
# -------------------------------
def ask(query, return_docs=False):
    retriever = db.as_retriever(search_kwargs={"k": 8})
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are a strict legal assistant answering ONLY about the Constitution of India.

STRICT RULES:
- Use ONLY the provided context
- If answer is not clearly present, say: "Not found in context"
- Do NOT use outside knowledge
- Do NOT mention any country except India

Context:
{context}

Question:
{query}
"""

    response = llm.invoke(prompt)

    # ✅ THIS IS THE IMPORTANT PART
    if return_docs:
        return response, docs
    else:
        return response
# -------------------------------
# 5. CLI Loop
# -------------------------------
if __name__ == "__main__":
    print("📜 Constitution of India RAG Bot (TinyLlama)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Ask: ")

        if query.lower() in ["exit", "quit"]:
            break

        answer = ask(query)

        print("\n🧠 Answer:\n", answer, "\n")