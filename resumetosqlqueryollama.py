# import matplotlib.pyplot as plt
import cv2
import numpy as np
import time
import os
import zipfile
import json
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
import ollama  # <-- CHANGED: Import ollama
# from google import genai  <-- REMOVED
# from dotenv import load_dotenv  <-- REMOVED

# --- 1. SETUP & HELPER FUNCTIONS ---

# --- REMOVED: Load environment variables ---
# --- REMOVED: Set up the Gemini client ---

# +++ ADDED: Set up the Ollama client +++
print("Connecting to local Ollama client...")
try:
    # Check if Ollama server is running by listing local models
    models_response = ollama.list()
    print("✅ Ollama server is running.")
    
    # List available models
    available_models = [m.get('model', m.get('name', 'Unknown')) for m in models_response.get('models', [])]
    print(f"Available models: {', '.join(available_models)}")
    
    # Check if required model exists
    REQUIRED_MODEL = 'llava:7b'  # Using llava:7b (vision-capable model)
    if not any(REQUIRED_MODEL in model for model in available_models):
        print(f"\n⚠️  WARNING: Required model '{REQUIRED_MODEL}' not found!")
        print(f"   Please download it with: ollama pull {REQUIRED_MODEL}")
        print(f"   Or use another installed vision model.")
        exit(1)
    
except Exception as e:
    print("❌ ERROR: Could not connect to Ollama server.")
    print("   Please ensure the Ollama application is running on your local machine.")
    print(f"   Error details: {e}")
    exit(1)
# +++ END ADDED SECTION +++


# Define file paths
# These folders will be created in the same directory as your script
resumes_folder = "Resumes"
output_folder_path = "processed_images_ollama"      # <-- CHANGED
tesseract_output_folder = "tesseract_output_ollama"  # <-- CHANGED
json_output_folder = "json_output_ollama"            # <-- CHANGED

# Poppler path (for PDF to image conversion on Windows)
poppler_path = os.path.join(os.path.dirname(__file__), "poppler-24.08.0", "Library", "bin")
if not os.path.exists(poppler_path):
    poppler_path = None  # Will try to use system PATH

# Tesseract path (for Windows)
tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(tesseract_path):
    pytesseract.pytesseract.tesseract_cmd = tesseract_path

# Ensure all output directories exist
os.makedirs(output_folder_path, exist_ok=True)
os.makedirs(tesseract_output_folder, exist_ok=True)
os.makedirs(json_output_folder, exist_ok=True)


# Convert the image to grayscale
def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def reduce_noise(gray_image):
    return cv2.GaussianBlur(gray_image, (5, 5), 0)

def binarize_image(blur_reduced_image):
    return cv2.adaptiveThreshold(
        blur_reduced_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, # Invert the colors (text becomes white)
        11, # Block size
        4   # Constant C
    )

def deskew_image(image):
    """
    Corrects the skew of an image by finding the minimum area rectangle
    of the text block and rotating accordingly.
    """
    # Find all non-zero (white) pixels
    coords = cv2.findNonZero(image)
    if coords is None:
        print("Warning: No contours found, skipping deskew.")
        return image

    # Get the minimum area bounding rectangle
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # The `cv2.minAreaRect` angle has a specific range.
    # We need to adjust it for our rotation.
    if angle < -45:
        angle = -(90 + angle)
    
    # Otherwise, angle is fine

    # Get the rotation matrix and rotate the image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed_image = cv2.warpAffine(image, M, (w, h),
                                        flags=cv2.INTER_CUBIC,
                                        borderMode=cv2.BORDER_REPLICATE)
    
    print(f"Detected skew angle: {angle:.2f} degrees")
    return deskewed_image


def process_one_image(image):
    image = convert_to_grayscale(image)
    print("Converted image to grayscale..")
    image = reduce_noise(image)
    print("Reduced noise in the image..")
    image = binarize_image(image)
    print("Binarized the image..")
    image = deskew_image(image)
    print("Corrected image orientation..")
    return image

# --- 2. PREP & PROCESS RESUME PDFS ---

print("--- STARTING STEP 1: PROCESSING PDFS ---")
if not os.path.exists(resumes_folder):
    print(f"Error: 'Resumes' folder not found. Please create it and add your PDFs.")
    exit(1)
else:
    pdf_count = sum(1 for f in os.listdir(resumes_folder) if f.endswith('.pdf'))
    print(f"Found {pdf_count} PDF files in Resumes folder")
    
    if pdf_count == 0:
        print("No PDF files found in Resumes folder!")
        exit(1)
    
    for resume_name in os.listdir(resumes_folder):
        if resume_name.endswith('.pdf'):
            print(f"\nProcessing resume: {resume_name}")
            resume_path = os.path.join(resumes_folder, resume_name)

            # Convert the first page of the PDF to an image
            try:
                print(f"Converting PDF to image...")
                pages = convert_from_path(resume_path, first_page=1, last_page=1, poppler_path=poppler_path)
                if pages:
                    image = cv2.cvtColor(np.array(pages[0]), cv2.COLOR_RGB2BGR)
                    processed_image = process_one_image(image)
                    output_path = os.path.join(output_folder_path, resume_name.replace('.pdf', '.png'))
                    cv2.imwrite(output_path, processed_image)
                    print(f"Saved processed image to: {output_path}")
                    print("-"*50)
                else:
                    print(f"Could not convert the first page of {resume_name} to an image.")
                    print("-"*50)
            except Exception as e:
                print(f"❌ ERROR processing {resume_name}: {e}")
                print(f"   This is likely because Poppler is not installed or not in PATH")
                print(f"   Install with: choco install poppler -y")
                print("-"*50)
                continue

    processed_count = sum(1 for f in os.listdir(output_folder_path) if f.endswith('.png'))
    print(f"\n✓ Processing completed. Generated {processed_count} images out of {pdf_count} PDFs.")
    
    if processed_count == 0:
        print("❌ No images were generated! Cannot proceed with text extraction.")
        print("   Please install Poppler and Tesseract first.")
        exit(1)

# --- 3. TEXT EXTRACTION (TESSERACT) ---

print("\n--- STARTING STEP 2: TEXT EXTRACTION ---")

# Check if Tesseract is installed
try:
    tesseract_version = pytesseract.get_tesseract_version()
    print(f"Tesseract version: {tesseract_version}")
except Exception as e:
    print(f"❌ ERROR: Tesseract is not installed or not in PATH!")
    print(f"   Error: {e}")
    print(f"   Install with: choco install tesseract -y")
    exit(1)

start_time_tesseract = time.time()

total_images_tesseract = sum(1 for entry in os.scandir(output_folder_path) if entry.name.endswith('.png'))
print(f"Total images in folder: {total_images_tesseract}")

for i, image_name in enumerate(os.listdir(output_folder_path), 1):
    if not image_name.endswith('.png'):
        continue
        
    print(f"Processing image {i}/{total_images_tesseract}: {image_name}")
    image_path = os.path.join(output_folder_path, image_name)
    print("Extracting text from image..")
    
    try:
        text = pytesseract.image_to_string(Image.open(image_path))
        output_path = os.path.join(tesseract_output_folder, image_name.replace(".png", ".txt"))
        with open(output_path, "w", encoding='utf-8') as f:
            f.write(text)

        print(f"Saved extracted text to {output_path}")
        print("-"*50)
    except Exception as e:
        print(f"Error during Tesseract extraction for {image_name}: {e}")
        print("-"*50)

print("Text Extraction Completed.")
print(f"Total time taken: {time.time() - start_time_tesseract:.2f} seconds")


# --- 4. INFORMATION EXTRACTION (OLLAMA) ---

print("\n--- STARTING STEP 3: INFORMATION EXTRACTION (OLLAMA) ---")

prompt = """
Extract key information from the given resume text and image.
Information to be extracted: Position, skills, summary, work_experience.

The text has been extracted from a resume using Tesseract OCR. Use this text and the provided image to extract information.
Do NOT make up or generate any data. If a field is not present in the text, leave it as a blank string ("").

For the "work_experience" field, summarize the person's experience into a short paragraph highlighting their key roles, achievements, and duration, based only on the extracted text and image.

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

start_time_ollama = time.time()

total_images_ollama = sum(1 for entry in os.scandir(output_folder_path) if entry.name.endswith('.png'))
print(f"Total images to process with Ollama: {total_images_ollama}")

for i, image_name in enumerate(os.listdir(output_folder_path), 1):
    if not image_name.endswith('.png'):
        continue
    
    print(f"Processing image {i}/{total_images_ollama}: {image_name}")
    image_path = os.path.join(output_folder_path, image_name)
    print(f"Loading image: {image_path}")

    # --- REMOVED: PIL Image.open(image_path) ---
    # We will pass the image path directly to Ollama

    # Handle both .png and .jpg (though we only make .png)
    base_name, _ = os.path.splitext(image_name)
    text_path = os.path.join(tesseract_output_folder, base_name + ".txt")

    if not os.path.exists(text_path):
        print(f"Warning: Text file not found for {image_name}. Skipping Ollama step.")
        print("-"*50)
        continue

    print(f"Loading extracted text: {text_path}")
    with open(text_path, "r", encoding='utf-8') as f:
        text = f.read()

    print("Extracting information from image and text..")

    prompt_with_text = prompt + text

    # --- REMOVED: contents = [ ... ] ---

    try:
        # +++ ADDED: Ollama chat call +++
        response = ollama.chat(
            model=REQUIRED_MODEL,  # Use the model defined at the start
            messages=[
                {
                    'role': 'user',
                    'content': prompt_with_text,
                    'images': [image_path] # Pass the file path to the image
                }
            ],
            format='json' # Request JSON output directly
        )
        # +++ END ADDED SECTION +++


        # ---- Safe response parsing (simplified for ollama) ----
        response_text = None
        if response and response.get('message') and response['message'].get('content'):
            response_text = response['message']['content']
        else:
            print("⚠️ No text content returned from model. Skipping this file.")
            print(f"Full response: {response}")
            continue

        # The 'format=json' parameter should return valid JSON,
        # but we still clean and parse safely.
        response_text = response_text.strip()

        try:
            extracted_information = json.loads(response_text)
        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to decode JSON for {image_name}: {e}")
            print(f"Raw model output: {response_text}")
            continue

        # Save JSON with correct name
        output_path = os.path.join(json_output_folder, base_name + ".json")
        with open(output_path, "w") as f:
            json.dump(extracted_information, f, indent=4)

        print(f"Saved extracted information to {output_path}")
        
        # --- REMOVED: time.sleep(10) ---
        # No rate limits for a local model

    except Exception as e:
        print(f"An error occurred with the Ollama API for {image_name}: {e}")
        
    print("-" * 50)


print("Information Extraction Completed.")
print(f"Total time taken: {time.time() - start_time_ollama:.2f} seconds")