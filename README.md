# NVIDIA NIM: LLM Inference & PDF RAG Assistant

Explore **NVIDIA NIM** through two Python examples: a direct chat-completions script using a Nemotron model, and a Streamlit application that answers questions about a collection of PDF documents using retrieval-augmented generation (RAG).

The repository is intended as a hands-on learning project for developers exploring hosted model inference, embeddings, vector search, and document question-answering.

## What’s inside?

| Example | File | What it does |
| | | |
| Direct NVIDIA NIM inference | `app.py` | Sends a chat-completions request to NVIDIA's API using the OpenAI-compatible client and streams the response. |
| PDF question-answering (RAG) | `finalapp.py` | Loads PDFs from `us_census/`, creates embeddings, indexes text with FAISS, retrieves relevant chunks, and generates an answer in Streamlit. |

## How the RAG application works

```mermaid
flowchart TD
    A[PDF files in us_census/] --> B[PyPDFDirectoryLoader]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[NVIDIA Embeddings]
    D --> E[FAISS vector index]
    F[User question] --> G[Retriever]
    E --> G
    G --> H[Relevant document chunks]
    H --> I[Nemotron chat model]
    I --> J[Answer in Streamlit]
```

1. **Load:** read PDF documents from the `us_census/` directory.
2. **Split:** divide document text into smaller overlapping chunks.
3. **Embed:** convert chunks into vectors with NVIDIA Embeddings.
4. **Retrieve:** use FAISS to find chunks relevant to a user's question.
5. **Generate:** pass the retrieved context and question to a Nemotron chat model.
6. **Display:** show the generated answer and retrieved context in the Streamlit interface.

## Tech stack

- **Model inference:** NVIDIA NIM API
- **Chat model:** `nvidia/nemotron-3-ultra-550b-a55b`
- **Embedding model:** `nvidia/nemotron-3.5-embed-1b`
- **LLM orchestration:** LangChain
- **Vector store:** FAISS (CPU)
- **Document loading:** LangChain Community / PyPDF
- **Interface:** Streamlit
- **Configuration:** python-dotenv

## Project structure

```text
NVIDIA-NIM/
├── us_census/                  # PDF documents used by the RAG demo
├── src/
│   └── _7_nimnvidia/
│       └── __init__.py
├── app.py                      # Direct NVIDIA NIM chat-completions example
├── finalapp.py                 # Streamlit PDF RAG application
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

## Getting started

### 1. Prerequisites

- Python **3.14 or newer**, as declared in `pyproject.toml`
- An NVIDIA API key for NVIDIA-hosted inference
- Git

Create or obtain an API key from the [NVIDIA API catalog](https://build.nvidia.com/).

> If a dependency does not yet support your installed Python version, use a Python version supported by the relevant packages and update the `requires-python` value in `pyproject.toml` accordingly.

### 2. Clone the repository

```bash
git clone https://github.com/Vinay980/NVIDIA-NIM.git
cd NVIDIA-NIM
```

### 3. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure your NVIDIA API key

Copy the example environment file:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Add your key to `.env`:

```env
NVIDIA_API_KEY=your_actual_nvidia_api_key
```

Keep `.env` private. It should never be committed or shared. The repository includes `.env.example` for documenting the required variable without exposing a secret.

## Run the examples

### Example 1: Direct model inference

```bash
python app.py
```

**Important:** the current `app.py` initializes the NVIDIA-compatible client with an empty API-key string. Before running it, update the client initialization to load the key from the environment:

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.getenv("NVIDIA_API_KEY")
if not api_key:
    raise ValueError("NVIDIA_API_KEY is missing. Add it to your .env file.")

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=api_key,
)
```

The script streams the model response to the terminal. It also prints reasoning content when the API response provides it.

### Example 2: Run the PDF RAG app

```bash
streamlit run finalapp.py
```

Open the local Streamlit URL shown in your terminal, enter a question about the PDFs, and use the **Documents Embedding** button to build the document index before asking questions.

## Current implementation notes

This repository reflects a learning/demo implementation. A few details are important when interpreting its behavior:

- The RAG script currently processes only the first **30 loaded documents** through `docs[:30]`.
- The FAISS index is held in Streamlit session state; it is not saved as a persistent on-disk index.
- The app displays retrieved chunk text, but it does not yet present polished, clickable source citations with page references.
- The current retriever uses the default similarity retrieval behavior; advanced retrieval strategies and evaluation are not implemented.
- The direct inference script and Streamlit RAG app are separate examples with different entry points.

## Potential next improvements

- Persist and reload the FAISS index so embeddings do not need to be recreated for every new session.
- Add PDF upload and document-management support.
- Display source filename and page number beside each answer.
- Add conversation history and follow-up question support.
- Experiment with MMR, hybrid retrieval, reranking, and retrieval evaluation.
- Add input validation, structured logging, and clearer API error handling.
- Add automated tests and a reproducible dependency lock file.

## Troubleshooting

**Missing API key**

Confirm that `.env` exists in the project root and contains a valid `NVIDIA_API_KEY`. For `app.py`, apply the environment-loading code shown above.

**PDFs are not being loaded**

Check that your PDF files are inside `us_census/` and that the files are readable.

**Model or API errors**

Check that the model is available to your NVIDIA API account, your key is valid, and your account's rate limits have not been exceeded. Model availability and API limits can change.

**Dependency installation issues**

Verify your Python version and install dependencies inside the activated virtual environment. If a package is incompatible with Python 3.14, use a compatible Python release and align the project's Python-version declaration.

## Learning outcomes

By exploring this project, you can practice:

- Calling hosted LLMs through an OpenAI-compatible API.
- Streaming model output.
- Generating document embeddings.
- Building a vector index with FAISS.
- Implementing a basic RAG pipeline with LangChain.
- Creating a simple AI application with Streamlit.

## Author

**Vinay Kumar Mahto**

- GitHub: [@Vinay980](https://github.com/Vinay980)
- Portfolio: [vinaykumarmahto.vercel.app](https://vinaykumarmahto.vercel.app)

---

If this project helps you learn, consider giving the repository a ⭐ and sharing suggestions or improvements through GitHub Issues.

