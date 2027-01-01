import numpy as np
import pandas as pd
from langchain_huggingface import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

products = pd.read_csv("smartcart_products.csv")
product_vectors = embedder.embed_documents(
    (products["name"] + ". " + products["description"]).tolist())

def cosine_similarity(a, b):
    """1 = same direction, 0 = unrelated, -1 = opposite."""
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
def rank_products(query, top_k=3):
    """Return the top_k products closest in meaning to the query."""
    query_vector = embedder.embed_query(query)
    scores = [
        cosine_similarity(query_vector, v)
        for v in product_vectors]
    ranked = products.assign(score=np.round(scores, 2))
    return ranked.sort_values("score", ascending=False).head(top_k)
 
if __name__ == "__main__":
    print(
        f"SmartCart similarity demo -- {len(products)} products. "
        "Type 'quit' to exit.")
 
    while True:
        query = input("\nSearch: ").strip()
 
        if query.lower() in ["quit", "exit", "bye"]:
            break
 
        if query == "":
            continue
 
        for _, p in rank_products(query).iterrows():
            bar = "#" * int(max(0, p["score"]) * 20)
            print(
                f" {p['score']:.2f} {bar:<20} "
                f"{p['name']} (Rs. {p['price_rs']:,})")
