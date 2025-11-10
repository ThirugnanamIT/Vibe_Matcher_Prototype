import pandas as pd
import numpy as np
import time
import os
import sys
from sklearn.metrics.pairwise import cosine_similarity
# Import the required local embedding library
from 
import SentenceTransformer

# --- Configuration & Constants ---
class Config:
    """Holds configuration parameters for the Vibe Matcher system."""
    # Note: API Key is no longer needed but kept for structure
    EMBEDDING_MODEL = "all-MiniLM-L6-v2" # Using a fast, local model
    EMBEDDING_DIM = 384                 # Dimension of the new model
    SIMILARITY_THRESHOLD = 0.70
    TOP_K_MATCHES = 3

# --- Global Client Initialization ---
# Initialize the local model instead of the OpenAI client
try:
    print(f"Loading local Sentence-Transformer model: {Config.EMBEDDING_MODEL}...")
    local_model = SentenceTransformer(Config.EMBEDDING_MODEL)
    print("✅ System Ready: Local embedding model initialized.")
    API_AVAILABLE = True # Indicates an embedding service is available (locally)
except Exception as e:
    print(f"❌ CRITICAL ERROR: Local model loading failed. Details: {e}")
    sys.exit(1)


# ==============================================================================
## Core Functions
# ==============================================================================

def generate_text_embedding(text: str) -> np.ndarray:
    """
    Generates an embedding vector using the local Sentence-Transformer model.
    """
    if not text:
        return np.zeros(Config.EMBEDDING_DIM) 

    # Generate the embedding using the loaded local model
    return local_model.encode(text, convert_to_numpy=True)


def find_top_matches(query_vector: np.ndarray, product_data_df: pd.DataFrame, k: int = Config.TOP_K_MATCHES) -> pd.DataFrame:
    """
    Calculates cosine similarity between the query vector and all product embeddings, 
    returning the top k results ranked by score. This part is unchanged.
    """
    
    # Extract product embeddings into a matrix
    product_embed_matrix = np.vstack(product_data_df['embedding'].values)
    
    # Reshape query vector for sklearn compatibility (1 row, D columns)
    query_vec_reshaped = query_vector.reshape(1, -1)
    
    # Compute Cosine Similarity
    similarity_scores = cosine_similarity(query_vec_reshaped, product_embed_matrix)[0]
    
    # Create a temporary DataFrame for ranking
    ranked_results = product_data_df.copy()
    ranked_results['sim_score'] = similarity_scores
    
    # Sort and return the top k
    return ranked_results.sort_values(by='sim_score', ascending=False).head(k)[['name', 'desc', 'sim_score']]


def check_confidence_and_fallback(top_matches_df: pd.DataFrame, threshold: float = Config.SIMILARITY_THRESHOLD):
    """Prints a message based on whether the best match meets the confidence threshold."""
    best_score = top_matches_df['sim_score'].iloc[0]
    
    if best_score < threshold:
        print(f"\n[Low Confidence Alert] Best score ({best_score:.4f}) is below threshold ({threshold}).")
        print("💡 Fallback Strategy: Please refine your query for a clearer 'vibe', or consider browsing trending collections.")
    else:
        print(f"\n[High Confidence Match] Best score is {best_score:.4f}.")


# ==============================================================================
## Main Execution Block
# ==============================================================================

def main():
    """Main function to run the Vibe Matcher prototype workflow."""
    
    # --- 1. Data Preparation ---
    print("\n" + "="*50)
    print("--- 1. Data Preparation ---")
    product_list = [
        {"name": "Boho Dress", "desc": "Flowy, earthy tones for festival vibes. Comfortable cotton blend.", "tags": ["boho", "cozy", "festival"]},
        {"name": "Leather Biker Jacket", "desc": "Sleek, black leather with silver hardware. Classic, rebellious street style.", "tags": ["urban", "rebel", "edgy"]},
        {"name": "Cashmere Sweater", "desc": "Oversized, soft knit in a pale gray. Perfect for a cozy, minimalist weekend look.", "tags": ["cozy", "minimalist", "luxe"]},
        {"name": "Neon Sports Bra", "desc": "High-impact design in vibrant electric lime. For an energetic gym session.", "tags": ["energetic", "sporty", "bold"]},
        {"name": "Structured Blazer", "desc": "Tailored, navy wool blazer. Sharp lines for a professional, chic business vibe.", "tags": ["chic", "professional", "structured"]},
        {"name": "Floral Summer Scarf", "desc": "Light silk scarf with delicate pink and white flower patterns. Very feminine and light.", "tags": ["feminine", "light", "floral"]},
        {"name": "Utility Cargo Pants", "desc": "Khaki, heavy-duty cargo pants with multiple pockets. Functional and rugged.", "tags": ["rugged", "utility", "functional"]}
    ]
    df_products = pd.DataFrame(product_list)
    print(f"Loaded {len(df_products)} products.")

    # --- 2. Embedding Generation ---
    print("\n--- 2. Generating Embeddings ---")
    df_products['embedding'] = df_products['desc'].apply(generate_text_embedding)
    print("Product embeddings generated.")

    # --- 3. Initial Test Query ---
    initial_vibe_query = "energetic urban chic"
    query_vector = generate_text_embedding(initial_vibe_query)
    
    print(f"\n--- 3. Running Initial Query: '{initial_vibe_query}' ---")
    top_matches = find_top_matches(query_vector, df_products)
    
    print(f"Top {Config.TOP_K_MATCHES} Matches:")
    print(top_matches.to_string(index=False, float_format="%.4f"))
    
    # --- 4. Edge Case Check ---
    check_confidence_and_fallback(top_matches)

    # --- 5. Test & Evaluation ---
    print("\n" + "="*50)
    print("--- 5. Test & Evaluation: Latency and Accuracy Metrics ---")
    
    test_queries = [
        "energetic urban chic", 
        "light and feminine",
        "professional business look",
        "cozy weekend wear"
    ]
    evaluation_log = []

    for query in test_queries:
        start_time = time.perf_counter()
        
        # System execution: Embed -> Match
        q_vec = generate_text_embedding(query)
        matches = find_top_matches(q_vec, df_products)
        
        end_time = time.perf_counter()
        
        latency_ms = (end_time - start_time) * 1000
        best_score = matches['sim_score'].iloc[0]
        
        evaluation_log.append({
            "query": query,
            "best_score": best_score,
            "is_good_match": best_score > Config.SIMILARITY_THRESHOLD,
            "latency_ms": latency_ms,
            "top_match": matches['name'].iloc[0]
        })
        
    eval_df = pd.DataFrame(evaluation_log)
    print("\nEvaluation Results Log:")
    print(eval_df.to_string(index=False, float_format="%.4f"))

    # --- 6. Reflection Note ---
    print("\n" + "="*50)
    print("### 6. Reflection (To be placed in your README or Notebook Markdown) ###")
    print("""
- **Scalability Solution:** For production, the `find_top_matches` function must be replaced by an Approximate Nearest Neighbor (ANN) index (e.g., Pinecone/Faiss) to handle millions of vectors efficiently.
- **Robustness:** Due to recurring Error 429 (Quota Exceeded) from the OpenAI API, the prototype was adapted to use the **Sentence-Transformer** model (all-MiniLM-L6-v2) to ensure a functional, semantically accurate vector search pipeline.
- **Future Accuracy:** Introducing user interaction data (clicks, purchases) to fine-tune a model or applying re-ranking after the vector search would significantly boost prediction accuracy.
    """)

if __name__ == "__main__":
    main()