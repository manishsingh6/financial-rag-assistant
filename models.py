
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

class ChatMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    timestamp: Optional[datetime] = None

class ChatRequest(BaseModel):
    message: str
    user_id: str
    session_id: str
    chat_history: Optional[List[ChatMessage]] = []

class ChatResponse(BaseModel):
    message: str
    sources: List[Dict[str, Any]] = []
    chart_data: Optional[Dict[str, Any]] = None
    session_id: str

class ProcessedFile(BaseModel):
    """Model for individual processed file information"""
    filename: str
    doc_id: Optional[str] = None
    status: str  # "processed" or "failed"
    file_type: Optional[str] = None
    size_mb: Optional[float] = None
    rag_status: Optional[str] = None  # "pending", "added", "failed"
    error: Optional[str] = None
    rag_error: Optional[str] = None

class UploadResponse(BaseModel):
    """Fixed model that matches the actual response structure"""
    message: str
    user_id: str
    session_id: str
    processed_files: List[ProcessedFile]  # Use the proper model instead of Dict

class UserSession(BaseModel):
    user_id: str
    session_id: str
    created_at: datetime
    last_activity: datetime
    document_count: int
    documents: List[Dict[str, Any]]

class DocumentMetadata(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    upload_time: datetime
    user_id: str
    session_id: str
    processing_status: str
    page_count: Optional[int] = None

class ChartConfig(BaseModel):
    chart_type: str  # "bar", "line", "pie", "scatter", etc.
    data: Dict[str, Any]
    title: str
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    styling: Optional[Dict[str, Any]] = None
