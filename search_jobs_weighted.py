import json
import os
import numpy as np
import ollama

# --- CONFIGURATION ---

# Folder containing all resume JSON files
RESUME_FOLDER = "json_output"

# Path to the database created in the previous step
JOB_EMBEDDINGS_PATH = "job_embeddings.json"

# Output settings
OUTPUT_FOLDER = "matched_job_weighted"

# The model used for generating embeddings
MODEL_NAME = "tazarov/all-minilm-l6-v2-f32:latest"

# --- WEIGHTS CONFIGURATION (Must sum to 1.0) ---
WEIGHTS = {
    "position": 0.5,   # Highest priority
    "location": 0.3,   # Second priority
    "skills": 0.2      # Remaining priority
}

def load_json(path):
    """Loads a JSON file."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_embedding(text):
    """Generates an embedding for a specific text string."""
    if not text or not text.strip():
        return np.zeros(384) # Return zero vector if text is empty (assuming 384 dims for minilm)
    
    try:
        response = ollama.embeddings(model=MODEL_NAME, prompt=text)
        return np.array(response["embedding"])
    except Exception as e:
        print(f"❌ Error connecting to Ollama: {e}")
        return np.zeros(384)

def cosine_similarity(vec_a, vec_b):
    """Calculates the cosine similarity between two vectors."""
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0 or norm_b == 0:
        return 0.0
        
    return np.dot(vec_a, vec_b) / (norm_a * norm_b)

def search_jobs():
    print("--- Starting Weighted Job Matching ---")
    print(f"Weights: Position={WEIGHTS['position']}, Location={WEIGHTS['location']}, Skills={WEIGHTS['skills']}")

    # 1. Get all resume JSON files
    if not os.path.exists(RESUME_FOLDER):
        print(f"❌ Error: Resume folder not found at {RESUME_FOLDER}")
        return
    
    resume_files = [f for f in os.listdir(RESUME_FOLDER) if f.endswith('.json')]
    
    if not resume_files:
        print(f"❌ Error: No JSON files found in {RESUME_FOLDER}")
        return

    # 2. Load Job Embeddings
    if not os.path.exists(JOB_EMBEDDINGS_PATH):
        print(f"❌ Error: Job database not found at {JOB_EMBEDDINGS_PATH}")
        return

    print(f"Loading job database: {JOB_EMBEDDINGS_PATH}")
    job_database = load_json(JOB_EMBEDDINGS_PATH)
    print(f"   Loaded {len(job_database)} jobs.")

    # 3. Create output folder
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # 4. Process each resume
    for idx, resume_file in enumerate(resume_files, 1):
        resume_path = os.path.join(RESUME_FOLDER, resume_file)
        print(f"\n{'='*60}")
        print(f"Processing [{idx}/{len(resume_files)}]: {resume_file}")
        
        resume_data = load_json(resume_path)

        # --- A. Generate Embeddings for Specific Sections ---
        
        # 1. Position Embedding
        pos_text = f"Job Role: {resume_data.get('Position', '')}"
        print("   Generating Position embedding...")
        vec_pos = get_embedding(pos_text)

        # 2. Location Embedding
        loc_text = f"Location: {resume_data.get('location', '')}"
        print("   Generating Location embedding...")
        vec_loc = get_embedding(loc_text)

        # 3. Skills & Experience Embedding (Combined)
        skills_text = f"""
        Skills: {resume_data.get('skills', '')}
        Experience: {resume_data.get('work_experience', '')}
        Summary: {resume_data.get('summary', '')}
        """
        print("   Generating Skills & Experience embedding...")
        vec_skills = get_embedding(skills_text)

        # --- B. Compare against Jobs ---
        print("   Calculating weighted scores...")
        scored_jobs = []

        for job in job_database:
            job_embedding = np.array(job['embedding'])
            
            # Calculate individual similarities against the Job Description
            # Note: We compare specific resume parts against the *entire* job embedding
            score_pos = cosine_similarity(vec_pos, job_embedding)
            score_loc = cosine_similarity(vec_loc, job_embedding)
            score_skills = cosine_similarity(vec_skills, job_embedding)

            # Apply Weighted Formula
            final_score = (
                (score_pos * WEIGHTS['position']) +
                (score_loc * WEIGHTS['location']) +
                (score_skills * WEIGHTS['skills'])
            )
            
            scored_jobs.append({
                "match_score": float(final_score),
                "breakdown": {
                    "pos_score": float(score_pos),
                    "loc_score": float(score_loc),
                    "skill_score": float(score_skills)
                },
                "job_details": job['metadata']
            })

        # --- C. Sort and Save ---
        scored_jobs.sort(key=lambda x: x['match_score'], reverse=True)
        top_10_jobs = scored_jobs[:10]

        output_filename = resume_file.replace('.json', '_weighted_matches.json')
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(top_10_jobs, f, indent=4)

        print(f"✅ Top 10 matches saved to: {output_path}")
        
        # Print top match for verification
        if top_10_jobs:
            top = top_10_jobs[0]
            print(f"   Top Match ({top['match_score']:.4f}): {top['job_details'].get('company', 'Unknown')} - {top['job_details'].get('job title', 'Unknown')}")

    print(f"\n{'='*60}")
    print("✅ Processing Complete.")

if __name__ == "__main__":
    search_jobs()