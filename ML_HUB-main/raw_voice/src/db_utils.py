import json
import os
from datetime import datetime
import logging
import uuid

# Set up logging
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "app.log"),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# Local storage paths
LOGS_FILE = os.path.join(LOG_DIR, "chat_logs.json")
DOCUMENTS_FILE = os.path.join(LOG_DIR, "documents.json")


def _load_json(filepath):
    """Load data from a JSON file."""
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []
    return []


def _save_json(filepath, data):
    """Save data to a JSON file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)


def get_db_connection():
    """No-op for compatibility - using local storage."""
    return None


def initialize_database():
    """Initialize local storage files."""
    if not os.path.exists(LOGS_FILE):
        _save_json(LOGS_FILE, [])
    if not os.path.exists(DOCUMENTS_FILE):
        _save_json(DOCUMENTS_FILE, [])
    logging.info("Local storage initialized.")


def insert_application_logs(session_id, user_query, gpt_response, model):
    """Inserts a log entry into the local chat logs."""
    logs = _load_json(LOGS_FILE)
    logs.append({
        "id": str(uuid.uuid4()),
        "session_id": session_id,
        "user_query": user_query,
        "gpt_response": gpt_response,
        "model": model,
        "created_at": datetime.utcnow().isoformat()
    })
    _save_json(LOGS_FILE, logs)
    logging.info("Log inserted successfully.")


def get_chat_history(session_id):
    """Retrieves chat history for a session from local storage."""
    logs = _load_json(LOGS_FILE)
    session_logs = [log for log in logs if log.get("session_id") == session_id]
    session_logs.sort(key=lambda x: x.get("created_at", ""))
    
    messages = []
    for log in session_logs:
        messages.extend([
            {"role": "human", "content": log["user_query"]},
            {"role": "ai", "content": log["gpt_response"]}
        ])
    return messages


def insert_document_record(filename):
    """Inserts a document record into local storage."""
    documents = _load_json(DOCUMENTS_FILE)
    file_id = str(uuid.uuid4())
    documents.append({
        "id": file_id,
        "filename": filename,
        "upload_timestamp": datetime.utcnow().isoformat()
    })
    _save_json(DOCUMENTS_FILE, documents)
    return file_id


def delete_document_record(file_id):
    """Deletes a document record from local storage."""
    documents = _load_json(DOCUMENTS_FILE)
    original_count = len(documents)
    documents = [doc for doc in documents if doc.get("id") != file_id]
    _save_json(DOCUMENTS_FILE, documents)
    deleted = len(documents) < original_count
    logging.info(f"Delete result for file_id {file_id}: deleted={deleted}")
    return deleted


def get_all_documents():
    """Retrieves all document records from local storage."""
    documents = _load_json(DOCUMENTS_FILE)
    documents.sort(key=lambda x: x.get("upload_timestamp", ""), reverse=True)
    return [
        {
            "id": doc["id"],
            "filename": doc["filename"],
            "upload_timestamp": datetime.fromisoformat(doc["upload_timestamp"])
        }
        for doc in documents
    ]