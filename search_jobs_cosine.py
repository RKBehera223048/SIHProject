import json
import os
import numpy as np
import ollama
from pathlib import Path

# --- CONFIGURATION ---

# Folder containing all resume JSON files
RESUME_FOLDER = "json_output"

# Path to the database created in the previous step
JOB_EMBEDDINGS_PATH = "job_embeddings.json"

# Output settings
OUTPUT_FOLDER = "matched_job"

# The same model used for generating the job embeddings
MODEL_NAME = "tazarov/all-minilm-l6-v2-f32:latest"

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def cosine_similarity(vec_a, vec_b):
    """Calculates the cosine similarity between two vectors."""
    vec_a = np.array(vec_a)
    vec_b = np.array(vec_b)
    
    if np.linalg.norm(vec_a) == 0 or np.linalg.norm(vec_b) == 0:
        return 0.0
        
    return np.dot(vec_a, vec_b) / (np.linalg.norm(vec_a) * np.linalg.norm(vec_b))

def search_jobs():
    print("--- Starting Job Matching for All Resumes ---")

    # 1. Get all resume JSON files
    if not os.path.exists(RESUME_FOLDER):
        print(f"❌ Error: Resume folder not found at {RESUME_FOLDER}")
        return
    
    resume_files = [f for f in os.listdir(RESUME_FOLDER) if f.endswith('.json')]
    
    if not resume_files:
        print(f"❌ Error: No JSON files found in {RESUME_FOLDER}")
        return
    
    print(f"Found {len(resume_files)} resume(s) to process")

    # 2. Load Job Embeddings once (reused for all resumes)
    if not os.path.exists(JOB_EMBEDDINGS_PATH):
        print(f"❌ Error: Job database not found at {JOB_EMBEDDINGS_PATH}")
        print("   Run the generate_embeddings.py script first.")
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
        print(f"{'='*60}")
        
        # Load resume data
        resume_data = load_json(resume_path)

        # 2. Create the Search Query Embedding
        # We combine the key fields from the resume to create a "semantic profile"
        query_text = f"""
        Position: {resume_data.get('Position', '')}
        Skills: {resume_data.get('skills', '')}
        Summary: {resume_data.get('summary', '')}
        Experience: {resume_data.get('work_experience', '')}
        """
        
        print("Generating embedding for the resume...")
        try:
            response = ollama.embeddings(model=MODEL_NAME, prompt=query_text)
            resume_embedding = response["embedding"]
        except Exception as e:
            print(f"❌ Error connecting to Ollama: {e}")
            continue

        # 3. Compare and Score
        print("Calculating similarity scores...")
        scored_jobs = []

        for job in job_database:
            job_embedding = job['embedding']
            
            # Calculate similarity (0 to 1, where 1 is a perfect match)
            score = cosine_similarity(resume_embedding, job_embedding)
            
            # We store the score and the metadata (excluding the raw embedding to save space)
            scored_jobs.append({
                "match_score": float(score), # Convert numpy float to python float for JSON serialization
                "job_details": job['metadata']
            })

        # 4. Sort and Filter Top 10
        # Sort descending by score
        scored_jobs.sort(key=lambda x: x['match_score'], reverse=True)
        
        top_10_jobs = scored_jobs[:10]

        # 5. Save to Output file (one file per resume)
        # Use the resume filename (without .json) as the output filename
        output_filename = resume_file.replace('.json', '_matches.json')
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(top_10_jobs, f, indent=4)

        print(f"\n✅ Success! Top 10 matched jobs saved to: {output_path}")
        
        # Optional: Print top 3 results to console
        print("\n--- Top 3 Matches ---")
        for i, job in enumerate(top_10_jobs[:3], 1):
            company = job['job_details'].get('company', 'Unknown Company')
            job_desc = job['job_details'].get('job description', '')[:60] + "..."
            print(f"{i}. Score: {job['match_score']:.4f}")
            print(f"   Company: {company}")
            print(f"   Job: {job_desc}")
    
    print(f"\n{'='*60}")
    print(f"✅ All {len(resume_files)} resumes processed successfully!")
    print(f"Results saved in: {OUTPUT_FOLDER}/")
    print(f"{'='*60}")

if __name__ == "__main__":
    search_jobs()