
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import List, Dict, Any, Optional
import asyncio
import os
import uuid
from datetime import datetime
import json
from pydantic import BaseModel
import logging


from document_processor import DocumentProcessor
from rag_engine import RAGEngine
from user_manager import UserManager
from chart_generator import ChartGenerator
from models import ChatRequest, ChatResponse, UploadResponse, UserSession, ProcessedFile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


app = FastAPI(title="Financial RAG Assistant", version="1.0.0")

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],  # Streamlit default
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Initialize components
document_processor = DocumentProcessor()
rag_engine = RAGEngine()
user_manager = UserManager()
chart_generator = ChartGenerator()

class SessionRequest(BaseModel):
    user_id: str
    session_id: str



@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    await rag_engine.initialize()
    await user_manager.initialize()



@app.post("/api/v1/upload", response_model=UploadResponse)
async def upload_documents(
    files: List[UploadFile] = File(...),
    user_id: str = Form(...),
    session_id: str = Form(...)
):
    """
    Upload multiple financial documents for processing and add to vector store
    FIXED: Properly construct UploadResponse with ProcessedFile models
    """
    try:
        logger.info(f"📤 Processing {len(files)} files for user {user_id[:8]}... session {session_id[:8]}...")

        # Validate inputs
        if not user_id or not session_id:
            raise HTTPException(status_code=400, detail="user_id and session_id are required")

        # Validate file types
        allowed_types = {
            'application/pdf',
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            'application/vnd.ms-excel',
            'text/csv',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'text/plain'
        }

        processed_files = []
        documents_for_rag = []

        for file in files:
            if file.content_type not in allowed_types:
                logger.warning(f"❌ Unsupported file type: {file.content_type} for {file.filename}")
                # Create ProcessedFile object for failed file
                failed_file = ProcessedFile(
                    filename=file.filename,
                    doc_id=None,
                    status="failed",
                    file_type=file.content_type,
                    error=f"Unsupported file type: {file.content_type}"
                )
                processed_files.append(failed_file)
                continue

            try:
                # Get file size for reporting
                file_content = await file.read()
                file_size_mb = len(file_content) / (1024 * 1024)
                await file.seek(0)  # Reset file position

                # Process document
                logger.info(f"📄 Processing {file.filename} ({file_size_mb:.2f}MB)...")
                doc_id = await document_processor.process_document(file, user_id, session_id)

                # Get processed document content for RAG
                document_content = await document_processor.get_document_content(doc_id)
                documents_for_rag.append(document_content)

                # Create ProcessedFile object for successful processing
                success_file = ProcessedFile(
                    filename=file.filename,
                    doc_id=doc_id,
                    status="processed",
                    file_type=file.content_type,
                    size_mb=round(file_size_mb, 2),
                    rag_status="pending"
                )
                processed_files.append(success_file)

                logger.info(f"✅ Successfully processed {file.filename}")

            except Exception as file_error:
                logger.error(f"❌ Error processing {file.filename}: {file_error}")
                # Create ProcessedFile object for processing failure
                failed_file = ProcessedFile(
                    filename=file.filename,
                    doc_id=None,
                    status="failed",
                    file_type=file.content_type,
                    error=str(file_error),
                    rag_status="failed"
                )
                processed_files.append(failed_file)

        # Add processed documents to RAG vector store
        if documents_for_rag:
            logger.info(f"🧠 Adding {len(documents_for_rag)} documents to RAG vector store...")
            try:
                await rag_engine.add_documents(user_id, session_id, documents_for_rag)
                logger.info("✅ Documents successfully added to vector store")

                # Update RAG status for successful files
                for pf in processed_files:
                    if pf.status == "processed" and pf.rag_status == "pending":
                        pf.rag_status = "added"

            except Exception as rag_error:
                logger.error(f"❌ Error adding documents to RAG: {rag_error}")
                # Update RAG status for failures
                for pf in processed_files:
                    if pf.status == "processed" and pf.rag_status == "pending":
                        pf.rag_status = "failed"
                        pf.rag_error = str(rag_error)

        # Update user session with processed files
        success_files = [pf for pf in processed_files if pf.status == "processed"]
        if success_files:
            # Convert ProcessedFile objects to dicts for user_manager
            success_files_dict = [pf.dict() for pf in success_files]
            await user_manager.update_session(user_id, session_id, success_files_dict)

        # Generate response message
        rag_success_files = [pf for pf in success_files if pf.rag_status == "added"]

        response_message = f"Successfully processed {len(success_files)} out of {len(files)} documents"
        if len(rag_success_files) < len(success_files):
            response_message += f". {len(success_files) - len(rag_success_files)} files failed RAG integration."
        if len(success_files) < len(files):
            response_message += f" {len(files) - len(success_files)} files failed processing."

        logger.info(f"📊 Upload complete: {response_message}")

        # FIXED: Return proper UploadResponse with ProcessedFile objects
        return UploadResponse(
            message=response_message,
            user_id=user_id,
            session_id=session_id,
            processed_files=processed_files  # List of ProcessedFile objects
        )

    except Exception as e:
        logger.error(f"❌ Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process chat messages and generate responses using RAG
    """
    try:
        # Validate user session
        session = await user_manager.get_session(request.user_id, request.session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")

        # Generate response using RAG
        response = await rag_engine.generate_response(
            query=request.message,
            user_id=request.user_id,
            session_id=request.session_id,
            chat_history=request.chat_history
        )

        # Check if chart generation is needed
        chart_data = None
        if await chart_generator.should_generate_chart(request.message, response["content"]):
            chart_data = await chart_generator.generate_chart(
                query=request.message,
                data=response.get("extracted_data"),
                chart_type=response.get("suggested_chart_type")
            )

        # Store conversation
        await user_manager.store_conversation(
            user_id=request.user_id,
            session_id=request.session_id,
            user_message=request.message,
            ai_response=response["content"],
            metadata={
                "sources": response.get("sources", []),
                "chart_data": chart_data
            }
        )

        return ChatResponse(
            message=response["content"],
            sources=response.get("sources", []),
            chart_data=chart_data,
            session_id=request.session_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/sessions")
async def create_new_sessions(payload: SessionRequest):
    """
    Get all sessions for a user
    """
    try:
        return await user_manager.create_session(payload.user_id, payload.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/sessions/{user_id}")
async def get_user_sessions(user_id: str):
    """
    Get all sessions for a user
    """
    try:
        sessions = await user_manager.get_user_sessions(user_id)
        return {"sessions": sessions}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/chat-history/{user_id}/{session_id}")
async def get_chat_history(user_id: str, session_id: str):
    """
    Get chat history for a specific session
    """
    try:
        history = await user_manager.get_chat_history(user_id, session_id)
        return {"chat_history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/v1/sessions/{user_id}/{session_id}")
async def delete_session(user_id: str, session_id: str):
    """
    Delete a specific session and its documents
    """
    try:
        await user_manager.delete_session(user_id, session_id)
        await rag_engine.delete_user_documents(user_id, session_id)
        return {"message": "Session deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/v1/health")
async def health_check():
    """
    Health check endpoint
    """
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
