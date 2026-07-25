# RAG Assistant — Multi-Format AI Document Q&A System

A Retrieval-Augmented Generation system for uploading documents (PDFs, DOCX, TXT, images), extracting text via OCR, and conversational Q&A using semantic search powered by NVIDIA LLMs.

## Features

- **Multi-Format Document Upload** — PDF, DOCX, TXT, and image files
- **OCR Text Extraction** via Tesseract for image documents with AI vision descriptions
- **Dual Retrieval Pipeline** combining TF-IDF and NVIDIA embedding-based vector search
- **Cosine Similarity Scoring** for accurate context retrieval
- **10-Turn Conversation Memory** for contextual multi-turn document interactions
- **AI Answer Generation** using NVIDIA Llama 3.2 Vision LLM with retrieved context
- **Image Generation** via NVIDIA Flux for visual content retrieval
- **CLIP/SigLIP Image-to-Image Matching** for brand detection (Nike, Adidas, etc.)
- **Firebase Integration** for cloud storage and Firestore session metadata
- **MongoDB-backed Document Storage** for chunk persistence and embedding vectors

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, Flask, FastAPI, Uvicorn |
| AI/LLM | NVIDIA NIM (Llama 3.2 Vision), NVIDIA Flux |
| Embeddings | NVIDIA nv-embedqa-e5-v5, CLIP/SigLIP |
| Database | MongoDB Atlas |
| OCR | Tesseract, PyTesseract |
| Cloud | Firebase Admin SDK (Firestore + Storage) |
| NLP | PyPDF, python-docx, Pillow |

## Project Structure

```
rag-assistant/
├── app.py                    # Main Flask/FastAPI application (1400+ lines)
├── templates/
│   └── index.html            # Web UI template
├── uploads/                  # Uploaded document storage
├── generated/                # AI-generated images
├── requirements.txt
├── package.json              # Firebase JS SDK
├── .env.example
├── FIREBASE_SETUP.md         # Firebase configuration guide
└── README.md
```

## Quick Start

### Prerequisites
- Python 3.8+
- MongoDB Atlas instance
- NVIDIA API key
- Tesseract OCR (for image processing)

### 1) Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2) Install Tesseract OCR

**Windows:** Download from https://github.com/UB-Mannheim/tesseract/releases

**macOS:**
```bash
brew install tesseract
```

**Linux:**
```bash
sudo apt-get install tesseract-ocr
```

### 3) Configure Environment
```bash
cp .env.example .env
# Add your NVIDIA_API_KEY, MONGO_URI, and Firebase credentials
```

### 4) Run the Application
```bash
uvicorn app:app --reload
```

Open http://localhost:8000

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web UI |
| `POST` | `/upload` | Upload documents (PDF, DOCX, TXT, images) |
| `POST` | `/ask` | Ask questions about uploaded documents |

## RAG Pipeline

```
Upload Document → Text Extraction (OCR for images) → Chunking → TF-IDF + Embedding Index → Question → Vector Retrieval → Llama 3.2 Vision → Answer
```

## Firebase Setup (Optional)

See [FIREBASE_SETUP.md](FIREBASE_SETUP.md) for detailed Firebase configuration including:
- Firebase project creation
- Service account key setup
- Firestore and Storage configuration

## Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `NVIDIA_API_KEY` | NVIDIA NIM API key | Yes |
| `MONGO_URI` | MongoDB Atlas connection string | Yes |
| `FIREBASE_CREDENTIALS` | Path to Firebase service account JSON | Optional |
| `FIREBASE_STORAGE_BUCKET` | Firebase Storage bucket name | Optional |
