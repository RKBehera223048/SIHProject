import os
import json
import time
from google import genai
from dotenv import load_dotenv

# --- 1. SETUP ---

# Load environment variables
load_dotenv()

# Set up the Gemini client
api_key = os.environ.get('GOOGLE_API_KEY')
if not api_key:
    raise ValueError("GOOGLE_API_KEY environment variable not set! Please set it in your terminal or .env file.")

genai_client = genai.Client(api_key=api_key)

# Define directories
tesseract_output_folder = "tesseract_output"
json_output_folder = "json_output"

# Ensure output directory exists
os.makedirs(json_output_folder, exist_ok=True)

# --- 2. DEFINE PROMPT ---

base_prompt = """
Extract key information from the given resume text.
Information to be extracted: Position, skills, summary, work_experience.

The text has been extracted from a resume using Tesseract OCR. Use only this text to extract information.
Do NOT make up or generate any data. If a field is not present in the text, leave it as a blank string ("").

For the "work_experience" field, summarize the person's experience into a short paragraph highlighting their key roles, achievements, and duration, based only on the extracted text.

Always give your response in the following JSON format:

{
    "Position": "",
    "skills": "",
    "summary": "",
    "work_experience": ""
}

Respond strictly in the specified JSON format without adding any extra commentary or explanation.

Here is the extracted text:
"""

# --- 3. PROCESS TEXT FILES WITH GEMINI ---

print("\n--- STARTING: TEXT TO JSON CONVERSION (GEMINI) ---")

if not os.path.exists(tesseract_output_folder):
    print(f"❌ Error: Folder '{tesseract_output_folder}' not found.")
    exit(1)

# Get list of text files
text_files = [f for f in os.listdir(tesseract_output_folder) if f.endswith('.txt')]
total_files = len(text_files)

print(f"Found {total_files} text files to process.")

start_time_gemini = time.time()

for i, filename in enumerate(text_files, 1):
    print(f"Processing file {i}/{total_files}: {filename}")
    
    file_path = os.path.join(tesseract_output_folder, filename)
    
    # Read the extracted text
    try:
        with open(file_path, "r", encoding='utf-8') as f:
            text_content = f.read()
    except Exception as e:
        print(f"❌ Error reading {filename}: {e}")
        continue

    if not text_content.strip():
        print(f"⚠️ Warning: {filename} is empty. Skipping.")
        continue

    # Combine prompt and text
    full_prompt = base_prompt + "\n" + text_content

    try:
        # Generate content (Text-only mode, since we aren't loading images)
        response = genai_client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=full_prompt
        )

        # ---- Safe response parsing ----
        response_text = None
        if hasattr(response, "text") and response.text:
            response_text = response.text
        elif hasattr(response, "candidates") and response.candidates:
            parts = response.candidates[0].content.parts
            if parts and hasattr(parts[0], "text"):
                response_text = parts[0].text

        if response_text is None:
            print("⚠️ No text returned from model. Skipping this file.")
            continue

        # Clean and parse JSON safely (remove Markdown code blocks if present)
        response_text = response_text.strip().replace('```json', '').replace('```', '')

        try:
            extracted_information = json.loads(response_text)
            
            # Save JSON
            output_filename = filename.replace(".txt", ".json")
            output_path = os.path.join(json_output_folder, output_filename)
            
            with open(output_path, "w", encoding='utf-8') as f:
                json.dump(extracted_information, f, indent=4)

            print(f"✅ Saved JSON to {output_path}")

        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to decode JSON for {filename}: {e}")
            # print(f"Raw model output: {response_text}") # Uncomment for debugging

        # Rate limit handling (Sleep to match Free Tier limits)
        print("Waiting 5 seconds to avoid rate limits...")
        time.sleep(5) 

    except Exception as e:
        print(f"❌ API Error for {filename}: {e}")
        
    print("-" * 50)

print("Conversion Completed.")
print(f"Total time taken: {time.time() - start_time_gemini:.2f} seconds")