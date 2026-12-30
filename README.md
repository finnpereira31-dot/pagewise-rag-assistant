# Pagewise | AI-Powered Business Intelligence Assistant

**Transform lengthy business documents into actionable insights.**

Pagewise is an AI-powered document intelligence application designed to help Business Analysts, Business Intelligence professionals, and Data Analysts accelerate requirements gathering, stakeholder analysis, and business discovery through natural language conversations.

Powered by Retrieval-Augmented Generation (RAG), Pagewise retrieves relevant information from uploaded PDF documents and generates answers with supporting source references.

---

## Business Problem

Before developing dashboards, reports, or analytical solutions, BI professionals often need to review extensive business documents to understand stakeholder expectations, business objectives, reporting requirements, and performance metrics.

Manually reviewing these documents can be time-consuming and can slow down the initial stages of a business intelligence project.

Pagewise addresses this challenge by allowing analysts to interact directly with business documents, ask relevant questions, and retrieve information without manually searching through every page.

## Proposed Solution

Pagewise combines semantic search, natural language processing, and generative AI to simplify business document analysis.

Users can upload a PDF, ask questions in natural language, receive document-grounded responses, and examine the original source passages to validate the information.

## Business Intelligence Use Cases

| Use Case | Purpose |
|---|---|
| Stakeholder Analysis | Identify stakeholders, responsibilities, and expectations |
| Requirements Gathering | Extract business and reporting requirements |
| KPI Identification | Discover relevant performance indicators and metrics |
| Dashboard Planning | Understand dashboard objectives and information needs |
| Business Discovery | Identify business problems, objectives, and opportunities |
| Project Scoping | Understand deliverables, constraints, and dependencies |
| Data Understanding | Identify documented data sources and requirements |
| Knowledge Management | Retrieve information from business documentation |

## Example Questions

- Who are the primary stakeholders in this project?
- What business problem are we trying to solve?
- What are the stakeholder requirements?
- Which KPIs should the dashboard track?
- What are the primary business objectives?
- What data sources are available?
- What are the expected project deliverables?
- What risks and constraints are mentioned?
- Who is the intended audience for the dashboard?

## Key Features

- Conversational PDF question-answering
- AI-powered semantic search
- Retrieval-Augmented Generation (RAG)
- Natural language response generation
- Page-level source references
- Limited conversational context
- Support for text-based PDFs up to 15 MB
- Interactive dark-themed interface
- Local AI inference without paid API keys

---

## System Architecture

```mermaid
flowchart TD
    A[Business Document PDF] --> B[PDF Text Extraction]
    B --> C[Document Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[FAISS Vector Index]

    F[Business Analyst Question] --> G[Question Embedding]
    G --> H[Semantic Similarity Search]
    E --> H
    H --> I[Retrieve Relevant Passages]
    I --> J[Qwen Language Model]
    J --> K[Document-Grounded Response]
    K --> L[Answer and Source References]
```

## How It Works

1. **Document Upload**  
   The user uploads a business requirements document, stakeholder document, report, or another text-based PDF.

2. **Text Extraction**  
   PyPDF extracts text from the document while preserving page references.

3. **Document Processing**  
   The extracted text is divided into smaller, overlapping passages.

4. **Vector Embeddings**  
   Sentence Transformers converts document passages into numerical representations.

5. **Semantic Retrieval**  
   FAISS identifies relevant passages based on the meaning of the user's question.

6. **AI Response Generation**  
   The Qwen language model uses the retrieved context to generate an answer.

7. **Source Verification**  
   Relevant source passages and page references are displayed for review.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Backend and application development |
| Gradio | Interactive frontend interface |
| Qwen 2.5 0.5B Instruct | AI response generation |
| Hugging Face Transformers | Language model integration |
| Sentence Transformers | Semantic text embeddings |
| All-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector indexing and similarity search |
| PyTorch | Model inference |
| PyPDF | PDF extraction |
| NumPy | Numerical processing |
| GitHub | Version control and project publishing |

## AI and Analytics Concepts

- Retrieval-Augmented Generation (RAG)
- Natural Language Processing (NLP)
- Large Language Models (LLMs)
- Semantic Search
- Vector Embeddings
- Vector Similarity Search
- Document Chunking
- Context-Based Response Generation
- Business Requirements Analysis
- Stakeholder Requirements Gathering

---

## Expected Business Value

- Reduce time spent manually reviewing business documents.
- Accelerate stakeholder and requirements discovery.
- Support more efficient dashboard planning.
- Improve accessibility of business information.
- Reduce repetitive document-search tasks.
- Support informed, data-driven decision-making.
- Allow analysts to focus more on generating insights.

These benefits represent the intended outcomes of the application. Quantitative productivity improvements have not yet been formally measured.

## Target Users

- Business Analysts
- Business Intelligence Analysts
- Data Analysts
- Business Operations Analysts
- Project Managers
- Business Consultants
- Researchers and Students

---

## Installation and Setup

### Requirements

- Python 3.13
- Internet connection for initial model downloads
- Sufficient memory and storage for local AI inference

### 1. Clone the repository

```bash
git clone https://github.com/finnpereira31-dot/pagewise-rag-assistant.git
cd pagewise-rag-assistant
```

### 2. Create a virtual environment on Windows

```powershell
py -3.13 -m venv .venv313
```

### 3. Install dependencies

```powershell
.\.venv313\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
```

### 4. Launch Pagewise

```powershell
.\.venv313\Scripts\python.exe pagewise_chat.py
```

### 5. Open the application

Visit the following address in your browser:

http://127.0.0.1:7860

The initial model download may take several minutes. Subsequent launches can reuse the downloaded models.

---

## Project Structure

```text
pagewise-rag-assistant/
│
├── pagewise_chat.py    # Main application
├── requirements.txt   # Python dependencies
├── .gitignore         # Excluded files and directories
└── README.md          # Project documentation
```

## Current Limitations

- Supports text-based PDFs rather than scanned documents.
- AI-generated responses may occasionally be inaccurate.
- Complex reasoning may be limited by the local language model.
- Response times depend on available computing resources.
- Users should verify answers against the original source passages.
- This application is a portfolio prototype, not a production enterprise solution.

## Future Roadmap

- [ ] Multi-document analysis
- [ ] Automated stakeholder identification
- [ ] Structured business requirements extraction
- [ ] Automated KPI recommendations
- [ ] Business document summarization
- [ ] Export requirements into Excel
- [ ] OCR support for scanned documents
- [ ] Advanced conversational memory
- [ ] Cloud deployment
- [ ] Performance benchmarking

---

## About the Developer

**Finn Pereira**

Business Analyst at HP | MS in Business Analytics, Virginia Tech

Interested in Business Intelligence, Data Analytics, Artificial Intelligence, and developing practical technology solutions that address real-world business challenges.

Pagewise demonstrates the integration of artificial intelligence and business intelligence to improve information discovery and support analytical workflows.

[LinkedIn](https://www.linkedin.com/in/finnpereira/) | [GitHub](https://github.com/finnpereira31-dot)

---

**Pagewise — Less time reading. More time analyzing.**
