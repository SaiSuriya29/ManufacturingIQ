# ManufacturingIQ – AI-Powered Manufacturing Quality Assistant

ManufacturingIQ is an AI-powered manufacturing quality assistant designed to help engineers investigate manufacturing defects and identify possible root causes using technical documents and quality-management references.

The application uses Retrieval-Augmented Generation (RAG) and an agent-based workflow to retrieve relevant technical evidence and generate structured troubleshooting responses.

It combines hybrid retrieval, cross-encoder reranking, evidence verification, and LLM-based answer generation to provide document-grounded manufacturing insights.

## Problem Statement

Manufacturing engineers often need to consult multiple technical manuals, process documents, and quality-management references when investigating production defects.

Finding relevant information across these documents can take time.

ManufacturingIQ aims to simplify this process by allowing users to describe a manufacturing problem in natural language and receive a structured response supported by retrieved document evidence.

## Key Features

- **Document-based question answering:** Ask manufacturing and quality-related questions using natural language.
- **PDF document processing:** Extract content from technical PDFs, including tables where supported.
- **Hybrid retrieval:** Combines BM25 keyword search and vector similarity search.
- **Reciprocal Rank Fusion (RRF):** Combines results from different retrieval methods.
- **Cross-encoder reranking:** Reorders retrieved documents based on their relevance to the query.
- **Evidence verification:** Reviews retrieved information before using it to generate an answer.
- **Agent-based workflow:** Uses LangGraph to organise the problem-solving process.
- **Structured responses:** Generates organised troubleshooting answers using retrieved technical references.
- **REST API:** Exposes the backend through FastAPI.
- **Interactive interface:** Provides a Streamlit-based user interface.
- **Docker support:** Containerizes the application using Docker.
- **Docker Compose:** Runs the frontend and backend as separate services.
- **Persistent storage:** Uses Docker volumes to preserve the vector database and Hugging Face model cache.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| LLM | Groq |
| Embeddings | BAAI/bge-base-en-v1.5 |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Hybrid Retrieval | Reciprocal Rank Fusion (RRF) |
| Reranking | BAAI/bge-reranker-base |
| RAG Framework | LangChain |
| Agent Workflow | LangGraph |
| Deep Learning | PyTorch (CPU-only Docker build) |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| PDF Processing | PyMuPDF, Camelot |
| Containerization | Docker |
| Container Orchestration | Docker Compose |

## System Architecture

```text
                  User Query
                      |
                      v
              Streamlit Frontend
                 (Port 8501)
                      |
                      v
               FastAPI Backend
                 (Port 8004)
                      |
                      v
             LangGraph Agent Workflow
                      |
                      v
                Hybrid Retrieval
                 /          \
                v            v
              BM25        ChromaDB
           Retrieval    Vector Search
                \            /
                 v          v
               Reciprocal Rank
                    Fusion
                      |
                      v
               Cross-Encoder
                 Reranking
                      |
                      v
              Evidence Verification
                      |
                      v
              LLM Answer Generation
                      |
                      v
              Structured Response
                      |
                      v
              Streamlit Frontend
```

## Docker Architecture

ManufacturingIQ uses Docker Compose to run the frontend and backend in separate containers.

```text
                  Docker Compose
                        |
              ---------------------
              |                   |
              v                   v
        Backend Container   Frontend Container
              |                   |
          FastAPI             Streamlit
          Port 8004           Port 8501
              |                   |
              |<------------------|
                Internal Network
              |
              v
         Persistent Storage
              |
       --------------------
       |                  |
       v                  v
    ChromaDB          Hugging Face
   Vector Database      Cache
```

### Docker Implementation

- **Separate services:** FastAPI backend and Streamlit frontend run in independent containers.
- **Container networking:** The frontend communicates with the backend through the Docker Compose service name `backend`.
- **Persistent vector storage:** A bind mount preserves the ChromaDB vector database on the host machine.
- **Model caching:** A named Docker volume preserves downloaded Hugging Face models.
- **CPU-only PyTorch:** Uses a CPU-only PyTorch build to avoid unnecessary NVIDIA CUDA dependencies.
- **Environment configuration:** The Groq API key is passed to the backend through environment variables.

### Docker Image Optimization

The original Docker image used a CUDA-enabled PyTorch build, even though the application was running on CPU.

Replacing it with CPU-only PyTorch removed unnecessary NVIDIA and Triton dependencies.

| Metric | Before | After |
|---|---:|---:|
| Docker image disk usage | 11.7 GB | 3.76 GB |
| Image content size | 3.96 GB | 928 MB |
| PyTorch build | CUDA-enabled | CPU-only |

The displayed Docker disk usage was reduced by approximately 68%.

*Note: Docker may share underlying image layers between services, so the displayed disk usage should not be interpreted as unique storage consumed by both images combined.*

## Application Demo

The following screenshots show responses generated by ManufacturingIQ, captured across consecutive parts of the Streamlit interface.

### Response 1

![Response - Part 1](assets/1.png)

![Response - Part 2](assets/2.png)

![Response - Part 3](assets/3.png)

### Response 2

![Response - Part 1](assets/4.png)

![Response - Part 2](assets/5.png)

![Response - Part 3](assets/6.png)

## Project Structure

```text
ManufacturingIQ/
│
├── assets/
│   ├── 1.png
│   ├── 2.png
│   ├── 3.png
│   ├── 4.png
│   ├── 5.png
│   └── 6.png
│
├── data/
│   └── raw/
│       ├── automotive_case_studies/
│       ├── manufacturing_process/
│       └── quality_management/
│
├── src/
│   ├── api.py
│   ├── app.py
│   ├── bm25_index.py
│   ├── config.py
│   ├── embeddings.py
│   ├── llm.py
│   ├── llm_hf.py
│   ├── pdf_loader.py
│   ├── problem_solving_agent.py
│   ├── rag_pipeline.py
│   ├── retriever.py
│   ├── streamlit_app.py
│   ├── text_splitter.py
│   └── vector_store.py
│
├── streamlit/
│   └── config.toml
│
├── main.py
├── requirements.txt
├── requirements-docker.txt
├── Dockerfile
├── compose.yaml
├── .dockerignore
├── .gitignore
└── README.md
```

*Generated files and local resources such as `vector_db/`, `.env`, virtual environments, and model caches are not included in the repository.*

## Getting Started

ManufacturingIQ can be run either locally using Python or through Docker Compose.

### Option 1: Run Using Docker Compose (Recommended)

#### Prerequisites

- Docker Desktop
- Git
- A Groq API key
- Manufacturing-related PDF documents

#### 1. Clone the Repository

```bash
git clone https://github.com/SaiSuriya29/ManufacturingIQ.git

cd ManufacturingIQ
```

#### 2. Configure Environment Variables

Create a `.env` file in the project root directory.

Add the following:

```env
GROQ_API_KEY=your_groq_api_key
MANUFACTURINGIQ_API_HOST=0.0.0.0
```

Replace `your_groq_api_key` with your actual Groq API key.

**Important:** Never upload your `.env` file or API keys to GitHub.

#### 3. Add PDF Documents

Place your permitted manufacturing and quality-management PDF documents inside:

```text
data/raw/
```

The original PDF documents are not included in the repository.

#### 4. Build and Start the Containers

From the project root directory, run:

```bash
docker compose up --build
```

Docker Compose will:

- Build the Docker images.
- Create the frontend and backend containers.
- Create an internal network for communication.
- Mount persistent storage volumes.
- Start the FastAPI backend and Streamlit frontend.

#### 5. Access the Application

Once the backend has finished processing the PDF documents and initializing the models, access the application:

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8004 |
| API Documentation | http://localhost:8004/docs |

The first startup may take several minutes because the application processes the supplied PDFs, creates document chunks, downloads embedding and reranking models, and initializes the vector database.

#### 6. Stop the Containers

To stop the application:

```bash
docker compose down
```

This stops and removes the containers and Compose network while preserving named volumes and host-mounted vector database files.

To rebuild the Docker images after modifying the application or dependencies:

```bash
docker compose up --build
```

### Option 2: Run Locally Using Python

#### Prerequisites

- Python 3.11
- Git
- A Groq API key
- Manufacturing-related PDF documents

#### 1. Clone the Repository

```bash
git clone https://github.com/SaiSuriya29/ManufacturingIQ.git

cd ManufacturingIQ
```

#### 2. Create a Virtual Environment

```bash
python3.11 -m venv venv
```

Activate it:

**macOS / Linux**

```bash
source venv/bin/activate
```

**Windows**

```bash
venv\Scripts\activate
```

#### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 4. Configure Environment Variables

Create a `.env` file in the project root directory:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not upload this file to GitHub.

#### 5. Add PDF Documents

Place the required manufacturing and quality-management PDFs inside:

```text
data/raw/
```

#### 6. Run the Backend

From the project root, execute:

```bash
python main.py
```

The backend initializes the document-processing and retrieval components, builds the problem-solving agent, and starts the FastAPI application.

#### 7. Run the Streamlit Interface

Open a second terminal, activate the same virtual environment, and execute:

```bash
streamlit run src/streamlit_app.py
```

Streamlit will provide a local URL where you can access the application.

## API Documentation

Once the FastAPI backend is running, interactive API documentation is available at:

```text
http://127.0.0.1:8004/docs
```

The backend exposes the application through a REST API.

## Implementation Notes

- The application uses ChromaDB for persistent vector storage.
- BM25 retrieval is created from the processed document chunks when the backend starts.
- The vector database is generated locally and is not included in the repository.
- On the first run, the application processes the supplied PDFs and builds the vector database.
- Subsequent runs can reuse the persisted vector database unless a rebuild is requested.
- Set `MANUFACTURINGIQ_REBUILD_VECTOR_STORE=1` when you intentionally want to rebuild the vector database.
- Hugging Face models are downloaded and cached locally or in the configured Docker volume.
- Docker Compose uses separate frontend and backend services.
- The frontend communicates with the backend using the internal Docker service address `http://backend:8004/ask`.
- The Docker configuration uses CPU-only PyTorch to avoid unnecessary CUDA dependencies.

## Limitations

- Answer quality depends on the relevance and quality of the supplied PDF documents.
- The application requires a valid Groq API key.
- The initial document-processing and vector database creation process can take time, depending on the number and size of the PDFs.
- Some PDF tables or scanned pages may not be extracted perfectly.
- Generated responses should be reviewed by qualified personnel before being used for actual manufacturing decisions.
- The Docker deployment currently uses CPU-based inference and processing.

## Future Improvements

- Comprehensive RAG answer-quality evaluation.
- Advanced agentic workflows and tool integration.
- Improved monitoring and observability.
- Cloud deployment using AWS.
- CI/CD automation.
- Further Docker image and application performance optimization.

---

**ManufacturingIQ**  
*AI-powered assistance for manufacturing quality troubleshooting.*
