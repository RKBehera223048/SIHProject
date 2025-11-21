import json
import os
import numpy as np
import ollama
import faiss  # The ANN Library by Facebook

# --- CONFIGURATION ---
RESUME_FOLDER = "json_output"
JOB_EMBEDDINGS_PATH = "job_embeddings.json"
OUTPUT_FOLDER = "matched_job_ann"
MODEL_NAME = "tazarov/all-minilm-l6-v2-f32:latest"
EMBEDDING_DIM = 384  # Dimension of the model used

# Weights for the Re-ranking phase
WEIGHTS = {
    "position": 0.5,
    "location": 0.3,
    "skills": 0.2
}

# How many candidates to fetch via ANN before filtering
CANDIDATE_LIMIT = 50 

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_embedding(text):
    """Generates embedding and normalizes it for Cosine Similarity."""
    if not text or not text.strip():
        return np.zeros(EMBEDDING_DIM)
    
    try:
        response = ollama.embeddings(model=MODEL_NAME, prompt=text)
        vec = np.array(response["embedding"], dtype='float32')
        
        # FAISS requires normalized vectors for Cosine Similarity (Inner Product)
        norm = np.linalg.norm(vec)
        if norm > 0:
            return vec / norm
        return vec
    except Exception as e:
        print(f"❌ Error connecting to Ollama: {e}")
        return np.zeros(EMBEDDING_DIM)

def build_faiss_index(job_database):
    """Creates the FAISS Index for high-speed searching."""
    print("   Building FAISS Index...")
    
    # 1. Convert job embeddings to Float32 Matrix
    embeddings = [job['embedding'] for job in job_database]
    matrix = np.array(embeddings).astype('float32')
    
    # 2. Normalize Matrix (Required for IndexFlatIP to act as Cosine Similarity)
    faiss.normalize_L2(matrix)

    # 3. Create Index (Inner Product = Cosine Similarity on normalized vectors)
    index = faiss.IndexFlatIP(EMBEDDING_DIM)
    index.add(matrix)
    
    print(f"   Index built with {index.ntotal} jobs.")
    return index, matrix # Return matrix too if we need raw access later

def search_jobs():
    print("--- Starting Job Matching using FAISS (ANN) ---")

    # 1. Load Job Data
    if not os.path.exists(JOB_EMBEDDINGS_PATH):
        print("❌ Job database not found.")
        return
    job_database = load_json(JOB_EMBEDDINGS_PATH)

    # 2. Build ANN Index
    index, _ = build_faiss_index(job_database)

    # 3. Process Resumes
    resume_files = [f for f in os.listdir(RESUME_FOLDER) if f.endswith('.json')]
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    for idx, resume_file in enumerate(resume_files, 1):
        print(f"\nProcessing [{idx}/{len(resume_files)}]: {resume_file}")
        resume_data = load_json(os.path.join(RESUME_FOLDER, resume_file))

        # --- STEP A: PREPARE VECTORS ---
        # We need specific vectors for reranking, and one "Main" vector for the ANN search
        
        # 1. Specific Vectors (for scoring)
        vec_pos = get_embedding(f"Job Role: {resume_data.get('Position', '')}")
        vec_loc = get_embedding(f"Location: {resume_data.get('location', '')}")
        skills_text = f"Skills: {resume_data.get('skills', '')} \n Summary: {resume_data.get('summary', '')}"
        vec_skills = get_embedding(skills_text)

        # 2. Search Vector (Combined for ANN Retrieval)
        # We search primarily on Position + Skills to find candidates
        search_query = f"Job Role: {resume_data.get('Position', '')} Skills: {resume_data.get('skills', '')}"
        vec_search = get_embedding(search_query).reshape(1, -1) # Reshape for FAISS

        # --- STEP B: RECALL (ANN Search) ---
        # Ask FAISS for the top 50 candidates. This is the "Fast" part.
        # D = distances (scores), I = indices (ID of the job in the list)
        D, I = index.search(vec_search, CANDIDATE_LIMIT)
        
        candidate_indices = I[0] # List of indices found

        # --- STEP C: RERANK (Precision Scoring) ---
        # Now we carefully score only these 50 candidates using your weights.
        
        scored_candidates = []
        
        for job_idx in candidate_indices:
            if job_idx == -1: continue # FAISS padding check
            
            job = job_database[job_idx]
            job_vec = np.array(job['embedding'])
            # Normalize job vec for manual calculation
            job_vec = job_vec / np.linalg.norm(job_vec)

            # Calculate Exact Weighted Score
            s_pos = np.dot(vec_pos, job_vec)
            s_loc = np.dot(vec_loc, job_vec)
            s_skill = np.dot(vec_skills, job_vec)
            
            weighted_score = (
                (s_pos * WEIGHTS['position']) + 
                (s_loc * WEIGHTS['location']) + 
                (s_skill * WEIGHTS['skills'])
            )

            scored_candidates.append({
                "match_score": float(weighted_score),
                "breakdown": {
                    "pos": float(s_pos), 
                    "loc": float(s_loc), 
                    "skill": float(s_skill)
                },
                "job_details": job['metadata']
            })

        # --- STEP D: SORT & SAVE ---
        # Sort the top 50 candidates to find the absolute best 10
        scored_candidates.sort(key=lambda x: x['match_score'], reverse=True)
        top_10 = scored_candidates[:10]

        output_path = os.path.join(OUTPUT_FOLDER, resume_file.replace('.json', '_ann_matches.json'))
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(top_10, f, indent=4)

        print(f"✅ Saved. Top Match: {top_10[0]['match_score']:.4f} - {top_10[0]['job_details'].get('job title', 'Unknown')}")

if __name__ == "__main__":
    search_jobs()