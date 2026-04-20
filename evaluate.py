import json
import os
from rag import ask


# -------------------------------
# Helper: robust matching
# -------------------------------
def is_relevant(doc_text, relevant_texts):
    doc_text = doc_text.lower()

    for rel in relevant_texts:
        rel = rel.lower()

        # word overlap matching
        rel_words = set(rel.split())
        doc_words = set(doc_text.split())

        overlap = len(rel_words & doc_words)

        # threshold (40% overlap)
        if len(rel_words) > 0 and (overlap / len(rel_words)) >= 0.4:
            return True

    return False


# -------------------------------
# Evaluate single query
# -------------------------------
def evaluate_query(query, relevant_texts, debug=False):
    answer, retrieved_docs = ask(query, return_docs=True)

    if debug:
        print("\n🔍 Query:", query)
        print("\nRetrieved Chunks:")
        for i, doc in enumerate(retrieved_docs):
            print(f"\n--- Chunk {i+1} ---")
            print(doc.page_content[:200])

    retrieved_count = len(retrieved_docs)
    relevant_count = len(relevant_texts)

    tp = 0

    for doc in retrieved_docs:
        if is_relevant(doc.page_content, relevant_texts):
            tp += 1

    precision = tp / retrieved_count if retrieved_count else 0
    recall = tp / relevant_count if relevant_count else 0

    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * (precision * recall) / (precision + recall)

    return precision, recall, f1


# -------------------------------
# Run evaluation
# -------------------------------
def run_evaluation():
    base_dir = os.path.dirname(__file__)
    file_path = os.path.join(base_dir, "test_queries.json")

    with open(file_path) as f:
        test_data = json.load(f)

    results = []

    total_p, total_r, total_f1 = 0, 0, 0

    for item in test_data:
        query = item["query"]
        relevant = item["relevant_chunks"]

        # enable debug for first query only
        debug = (len(results) == 0)

        p, r, f1 = evaluate_query(query, relevant, debug=debug)

        total_p += p
        total_r += r
        total_f1 += f1

        results.append({
            "query": query,
            "precision": round(p, 2),
            "recall": round(r, 2),
            "f1": round(f1, 2)
        })

    print("\n📊 Evaluation Results:\n")
    for r in results:
        print(r)

    n = len(results)

    print("\n📈 Averages:")
    print(f"Precision: {total_p/n:.2f}")
    print(f"Recall:    {total_r/n:.2f}")
    print(f"F1 Score:  {total_f1/n:.2f}")


if __name__ == "__main__":
    run_evaluation()