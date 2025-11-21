# Resume-to-Job Matching System

An intelligent resume parsing and job matching system that uses AI and semantic search to match candidates with suitable job opportunities.

## Features

- **Multi-AI Resume Parsing**: Extract structured data from resume images using:
  - OpenAI GPT-4o Vision API
  - Google Gemini API
  - Ollama (local LLM)
  
- **OCR Processing**: Convert PDF resumes to text using Tesseract and Poppler

- **Semantic Job Matching**: Multiple matching algorithms:
  - Cosine similarity with embeddings
  - ANN (Approximate Nearest Neighbors)
  - Weighted scoring systems
  
- **Batch Processing**: Process multiple resumes simultaneously

## Project Structure

```
SIHProject/
├── resumeimgtosqlqueryOpenAI.py    # OpenAI-based resume parser
├── resumeimgtosqlqueryGemini.py    # Gemini-based resume parser
├── resumetosqlqueryollama.py       # Ollama-based resume parser
├── generate_embeddings.py          # Generate job embeddings
├── search_jobs.py                  # Cosine similarity job matching
├── search_jobs_ann.py              # ANN-based job matching
├── search_jobs_weighted.py         # Weighted scoring matching
├── search_jobs_weighted_optimized.py
├── Data.csv                        # Job database (761 positions)
├── job_embeddings.json            # Pre-computed job embeddings
├── json_output/                   # Parsed resume JSONs
├── matched_job/                   # Job matching results
├── Resumes/                       # Input resume PDFs/images
└── tesseract_output/              # OCR extracted text
```

## Prerequisites

### Software Requirements
- Python 3.13+
- Tesseract OCR (v5.5.0)
- Poppler (for PDF processing)
- Ollama (for local LLM)

### Python Packages
```bash
pip install opencv-python numpy pandas pdf2image pillow pytesseract openai ollama tqdm python-dotenv
```

## Setup

1. **Install Tesseract OCR**:
   - Download from: https://github.com/tesseract-ocr/tesseract
   - Add to system PATH

2. **Install Poppler**:
   - Windows: Download from https://github.com/oschwartz10612/poppler-windows
   - Extract to project folder

3. **Install Ollama** (for local processing):
   ```bash
   # Download from https://ollama.ai
   ollama pull llava:7b
   ollama pull tazarov/all-minilm-l6-v2-f32:latest
   ```

4. **Configure API Keys**:
   Create a `.env` file in the project root:
   ```
   OPENAI_API_KEY=your_openai_api_key
   GEMINI_API_KEY=your_gemini_api_key
   ```

## Usage

### 1. Parse Resumes

**Using OpenAI (recommended for accuracy)**:
```bash
python resumeimgtosqlqueryOpenAI.py
```

**Using Gemini**:
```bash
python resumeimgtosqlqueryGemini.py
```

**Using Ollama (free, local)**:
```bash
python resumetosqlqueryollama.py
```

### 2. Generate Job Embeddings

```bash
python generate_embeddings.py
```

This creates `job_embeddings.json` from `Data.csv` (761 jobs).

### 3. Match Resumes to Jobs

**Standard cosine similarity**:
```bash
python search_jobs.py
```

**ANN-based (faster for large datasets)**:
```bash
python search_jobs_ann.py
```

**Weighted scoring**:
```bash
python search_jobs_weighted_optimized.py
```

## Output

- **Parsed Resumes**: `json_output/{resume_name}.json`
- **Job Matches**: `matched_job/{resume_name}_matches.json`

Each match includes:
- Match score (0-1, higher is better)
- Company name
- Job description
- Required qualifications
- Location

## Technical Details

### Resume Parsing Pipeline
1. PDF → Images (pdf2image + Poppler)
2. Image preprocessing (grayscale, denoise, binarize, deskew)
3. OCR text extraction (Tesseract)
4. AI-based structured extraction (GPT-4o/Gemini/Ollama)

### Job Matching Pipeline
1. Convert resume to semantic embedding (384 dimensions)
2. Compare with 761 pre-computed job embeddings
3. Calculate cosine similarity scores
4. Return top 10 matches

### Models Used
- **OpenAI**: gpt-4o-mini (vision + text)
- **Gemini**: gemini-2.0-flash-exp
- **Ollama**: 
  - llava:7b (vision)
  - tazarov/all-minilm-l6-v2-f32 (embeddings)

## Dataset

The `Data.csv` contains 761 job listings with:
- Company name
- Job description
- Required qualifications
- Location

## Performance

- Resume parsing: ~10-30 seconds per resume
- Job matching: ~2-5 seconds per resume (with pre-computed embeddings)
- Batch processing: Supports unlimited resumes

## License

[Add your license here]

## Contributors

[Add your name/team here]

## Acknowledgments

- Smart India Hackathon (SIH) Project
- OpenAI, Google Gemini, Ollama for AI models
