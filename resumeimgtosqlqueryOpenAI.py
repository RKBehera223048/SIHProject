import cv2
import numpy as np
import time
import os
import zipfile
import json
import base64
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
from openai import OpenAI 
from dotenv import load_dotenv

# --- 1. SETUP & HELPER FUNCTIONS ---

# Load environment variables from .env file
load_dotenv()

# Set up the OpenAI client
api_key = os.environ.get('OPENAI_API_KEY')
if not api_key:
    raise ValueError("OPENAI_API_KEY environment variable not set! Please set it in your terminal or .env file.")

client = OpenAI(api_key=api_key)

# Define file paths
resumes_folder = "Resumes"
output_folder_path = "processed_images"
tesseract_output_folder = "tesseract_output"
json_output_folder = "json_output"

# Poppler path (for PDF to image conversion on Windows)
# Adjust this path if your poppler version differs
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

# --- Image Processing Functions ---

def convert_to_grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def reduce_noise(gray_image):
    return cv2.GaussianBlur(gray_image, (5, 5), 0)

def binarize_image(blur_reduced_image):
    return cv2.adaptiveThreshold(
        blur_reduced_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 
        11, 
        4
    )

def deskew_image(image):
    coords = cv2.findNonZero(image)
    if coords is None:
        print("Warning: No contours found, skipping deskew.")
        return image

    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    if angle < -45:
        angle = -(90 + angle)
    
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

# --- Helper to Encode Image for OpenAI ---
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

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
                print("-"*50)
                continue

    processed_count = sum(1 for f in os.listdir(output_folder_path) if f.endswith('.png'))
    print(f"\n✓ Processing completed. Generated {processed_count} images out of {pdf_count} PDFs.")
    
    if processed_count == 0:
        print("❌ No images were generated! Cannot proceed with text extraction.")
        exit(1)

# --- 3. TEXT EXTRACTION (TESSERACT) ---

print("\n--- STARTING STEP 2: TEXT EXTRACTION ---")

try:
    tesseract_version = pytesseract.get_tesseract_version()
    print(f"Tesseract version: {tesseract_version}")
except Exception as e:
    print(f"❌ ERROR: Tesseract is not installed or not in PATH!")
    print(f"   Error: {e}")
    exit(1)

start_time_tesseract = time.time()

total_images_tesseract = sum(1 for entry in os.scandir(output_folder_path) if entry.name.endswith('.png'))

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


# --- 4. INFORMATION EXTRACTION (OPENAI GPT-4o-mini) ---

print("\n--- STARTING STEP 3: INFORMATION EXTRACTION (OPENAI) ---")

system_instruction = """
You are a precise data extraction assistant. 
Extract key information from the provided resume image and text.
Information to be extracted: Position, skills, summary, work_experience.

For the "work_experience" field, summarize the person's experience into a short paragraph highlighting their key roles, achievements, and duration.
Do NOT make up or generate any data. If a field is not present, return a blank string ("").

Respond strictly in the specified JSON format.
"""

json_structure = """
{
    "Position": "",
    "skills": "",
    "summary": "",
    "work_experience": ""
}
"""

start_time_openai = time.time()
total_images_openai = sum(1 for entry in os.scandir(output_folder_path) if entry.name.endswith('.png'))
print(f"Total images to process with OpenAI: {total_images_openai}")

for i, image_name in enumerate(os.listdir(output_folder_path), 1):
    if not image_name.endswith('.png'):
        continue
    
    print(f"Processing image {i}/{total_images_openai}: {image_name}")
    image_path = os.path.join(output_folder_path, image_name)
    base_name, _ = os.path.splitext(image_name)
    text_path = os.path.join(tesseract_output_folder, base_name + ".txt")

    if not os.path.exists(text_path):
        print(f"Warning: Text file not found for {image_name}. Skipping step.")
        continue

    print(f"Loading extracted text: {text_path}")
    with open(text_path, "r", encoding='utf-8') as f:
        extracted_text = f.read()

    print("Encoding image to Base64...")
    try:
        base64_image = encode_image(image_path)
    except Exception as e:
        print(f"Error encoding image {image_name}: {e}")
        continue

    print("Sending request to OpenAI (gpt-4o-mini)...")

    user_prompt = f"Here is the OCR extracted text:\n{extracted_text}\n\nUsing the attached image and this text, fill out the JSON structure:\n{json_structure}"

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",  # <--- CHANGED TO MINI HERE
            messages=[
                {
                    "role": "system", 
                    "content": system_instruction
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
        )

        # Parse response
        response_content = response.choices[0].message.content
        
        try:
            extracted_information = json.loads(response_content)
        except json.JSONDecodeError as e:
            print(f"⚠️ Failed to decode JSON for {image_name}: {e}")
            print(f"Raw model output: {response_content}")
            continue

        # Save JSON
        output_path = os.path.join(json_output_folder, base_name + ".json")
        with open(output_path, "w") as f:
            json.dump(extracted_information, f, indent=4)

        print(f"Saved extracted information to {output_path}")
        
        # Rate limit handling (mini is faster/cheaper, but good to keep a small buffer)
        print("Waiting for 1 second...")
        time.sleep(1)

    except Exception as e:
        print(f"An error occurred with the OpenAI API for {image_name}: {e}")
        
    print("-" * 50)

print("Information Extraction Completed.")
print(f"Total time taken: {time.time() - start_time_openai:.2f} seconds")