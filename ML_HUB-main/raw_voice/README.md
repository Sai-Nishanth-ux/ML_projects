# RAG Voice Chatbot

**Author:** Nishanth G

An AI-powered conversational tool that uses Retrieval-Augmented Generation (RAG) to provide context-aware responses. Upload documents (PDF, DOCX, HTML), index their contents, and interact with a chatbot to retrieve and discuss information.

## Tech Stack

- **Frontend:** Streamlit
- **Backend:** FastAPI
- **Database:** MongoDB
- **Vector Store:** ChromaDB
- **Language Model:** Google Gemini-1.5-Flash
- **Embedding Model:** HuggingFace all-MiniLM-L6-v2

## Features

- Document upload (PDF, DOCX, HTML)
- Document indexing with vector embeddings
- RAG-powered conversational interface
- Persistent chat history
- Document management

## Project Structure

```
raw_voice/
├── src/                    # Source code
│   ├── main.py            # FastAPI backend
│   └── streamlit_app.py   # Streamlit frontend
├── Images/                 # Project images
├── requirements.txt        # Python dependencies
└── render.yaml            # Deployment config
```

## Setup

### Prerequisites

- Python 3.8+
- MongoDB instance
- Google Generative AI API Key

### Installation

1. Create and activate virtual environment:

```bash
python -m venv venv
venv\Scripts\activate  # Windows
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create `.env` file with:

```
DB_URI=your_mongodb_connection_string
DB_NAME=your_database_name
GEMINI_API_KEY=your_google_api_key
API_URL=http://localhost:8000
RETRIEVER_K=5
LLM_TEMPERATURE=0.7
```

### Running

1. Start the FastAPI backend:

```bash
uvicorn src.main:app --reload
```

2. Start the Streamlit frontend:

```bash
streamlit run src/streamlit_app.py
```

## Architecture

![Flowchart](Images/RAG.png)

## License

MIT
