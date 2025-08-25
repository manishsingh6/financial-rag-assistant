
import asyncio
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import uuid
import aiofiles
from collections import defaultdict

class UserManager:
    def __init__(self):
        self.sessions = defaultdict(dict)  # user_id -> {session_id: session_data}
        self.chat_history = defaultdict(list)  # f"{user_id}:{session_id}" -> messages
        self.storage_dir = "user_data"
        self.session_timeout = timedelta(hours=24)  # Sessions expire after 24 hours

    async def initialize(self):
        """Initialize user manager and load existing data"""
        os.makedirs(self.storage_dir, exist_ok=True)
        await self._load_existing_data()
        print("User Manager initialized successfully")

    async def _load_existing_data(self):
        """Load existing user sessions and chat history"""
        try:
            # Load sessions
            sessions_file = os.path.join(self.storage_dir, "sessions.json")
            if os.path.exists(sessions_file):
                async with aiofiles.open(sessions_file, "r") as f:
                    content = await f.read()
                    self.sessions = defaultdict(dict, json.loads(content))

            # Load chat histories
            chat_dir = os.path.join(self.storage_dir, "chat_history")
            if os.path.exists(chat_dir):
                for filename in os.listdir(chat_dir):
                    if filename.endswith(".json"):
                        session_key = filename[:-5]  # Remove .json extension
                        filepath = os.path.join(chat_dir, filename)
                        async with aiofiles.open(filepath, "r") as f:
                            content = await f.read()
                            self.chat_history[session_key] = json.loads(content)

        except Exception as e:
            print(f"Error loading existing data: {e}")

    async def create_session(self, user_id: str = None, session_id: str = None) -> tuple[str, str]:
        """Create a new user session"""
        if not user_id:
            user_id = str(uuid.uuid4())
        if not session_id:
            session_id = str(uuid.uuid4())

        session_data = {
            "session_id": session_id,
            "user_id": user_id,
            "created_at": datetime.now().isoformat(),
            "last_activity": datetime.now().isoformat(),
            "document_count": 0,
            "documents": [],
            "status": "active"
        }

        self.sessions[user_id][session_id] = session_data
        await self._save_sessions()

        return user_id, session_id

    async def get_session(self, user_id: str, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session data for a user"""
        session = self.sessions.get(user_id, {}).get(session_id)

        if session:
            # Check if session has expired
            last_activity = datetime.fromisoformat(session["last_activity"])
            if datetime.now() - last_activity > self.session_timeout:
                await self.delete_session(user_id, session_id)
                return None

            # Update last activity
            session["last_activity"] = datetime.now().isoformat()
            await self._save_sessions()

        return session

    async def update_session(
        self, 
        user_id: str, 
        session_id: str, 
        processed_files: List[Dict[str, str]]
    ):
        """Update session with new document information"""
        if user_id in self.sessions and session_id in self.sessions[user_id]:
            session = self.sessions[user_id][session_id]
            session["documents"].extend(processed_files)
            session["document_count"] = len(session["documents"])
            session["last_activity"] = datetime.now().isoformat()

            await self._save_sessions()

    async def get_user_sessions(self, user_id: str) -> List[Dict[str, Any]]:
        """Get all sessions for a user"""
        user_sessions = self.sessions.get(user_id, {})

        # Filter out expired sessions
        active_sessions = []
        for session_id, session_data in user_sessions.items():
            last_activity = datetime.fromisoformat(session_data["last_activity"])
            if datetime.now() - last_activity <= self.session_timeout:
                active_sessions.append(session_data)
            else:
                # Clean up expired session
                await self.delete_session(user_id, session_id)

        # Sort by last activity (most recent first)
        active_sessions.sort(key=lambda x: x["last_activity"], reverse=True)
        return active_sessions

    async def delete_session(self, user_id: str, session_id: str):
        """Delete a user session and its data"""
        # Remove from sessions
        if user_id in self.sessions and session_id in self.sessions[user_id]:
            del self.sessions[user_id][session_id]

            # If no sessions left for user, remove user entry
            if not self.sessions[user_id]:
                del self.sessions[user_id]

        # Remove chat history
        session_key = f"{user_id}:{session_id}"
        if session_key in self.chat_history:
            del self.chat_history[session_key]

            # Delete chat history file
            chat_file = os.path.join(self.storage_dir, "chat_history", f"{session_key}.json")
            if os.path.exists(chat_file):
                os.unlink(chat_file)

        await self._save_sessions()

    async def store_conversation(
        self,
        user_id: str,
        session_id: str,
        user_message: str,
        ai_response: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Store conversation message"""
        session_key = f"{user_id}:{session_id}"

        # Create conversation entry
        conversation_entry = {
            "timestamp": datetime.now().isoformat(),
            "user_message": user_message,
            "ai_response": ai_response,
            "metadata": metadata or {}
        }

        # Add to memory
        if session_key not in self.chat_history:
            self.chat_history[session_key] = []

        self.chat_history[session_key].append(conversation_entry)

        # Keep only last 50 messages to manage memory
        if len(self.chat_history[session_key]) > 50:
            self.chat_history[session_key] = self.chat_history[session_key][-50:]

        # Save to file
        await self._save_chat_history(session_key)

        # Update session last activity
        if user_id in self.sessions and session_id in self.sessions[user_id]:
            self.sessions[user_id][session_id]["last_activity"] = datetime.now().isoformat()
            await self._save_sessions()

    async def get_chat_history(
        self, 
        user_id: str, 
        session_id: str,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """Get chat history for a session"""
        session_key = f"{user_id}:{session_id}"
        history = self.chat_history.get(session_key, [])

        # Return last 'limit' messages
        return history[-limit:] if history else []

    async def get_formatted_chat_history(
        self,
        user_id: str,
        session_id: str,
        limit: int = 10
    ) -> List[Dict[str, str]]:
        """Get formatted chat history for RAG context"""
        history = await self.get_chat_history(user_id, session_id, limit)

        formatted_history = []
        for entry in history:
            formatted_history.append({
                "role": "user",
                "content": entry["user_message"]
            })
            formatted_history.append({
                "role": "assistant",
                "content": entry["ai_response"]
            })

        return formatted_history

    async def _save_sessions(self):
        """Save sessions to file"""
        try:
            sessions_file = os.path.join(self.storage_dir, "sessions.json")
            async with aiofiles.open(sessions_file, "w") as f:
                await f.write(json.dumps(dict(self.sessions), indent=2))
        except Exception as e:
            print(f"Error saving sessions: {e}")

    async def _save_chat_history(self, session_key: str):
        """Save chat history for a specific session"""
        try:
            chat_dir = os.path.join(self.storage_dir, "chat_history")
            os.makedirs(chat_dir, exist_ok=True)

            chat_file = os.path.join(chat_dir, f"{session_key}.json")
            async with aiofiles.open(chat_file, "w") as f:
                await f.write(json.dumps(self.chat_history[session_key], indent=2))
        except Exception as e:
            print(f"Error saving chat history: {e}")

    async def cleanup_expired_sessions(self):
        """Clean up expired sessions (call this periodically)"""
        current_time = datetime.now()
        users_to_remove = []

        for user_id, user_sessions in self.sessions.items():
            sessions_to_remove = []

            for session_id, session_data in user_sessions.items():
                last_activity = datetime.fromisoformat(session_data["last_activity"])
                if current_time - last_activity > self.session_timeout:
                    sessions_to_remove.append(session_id)

            # Remove expired sessions
            for session_id in sessions_to_remove:
                await self.delete_session(user_id, session_id)

            # Mark user for removal if no sessions left
            if not self.sessions.get(user_id):
                users_to_remove.append(user_id)

        # Remove empty user entries
        for user_id in users_to_remove:
            if user_id in self.sessions:
                del self.sessions[user_id]

        await self._save_sessions()

    async def get_session_statistics(self, user_id: str) -> Dict[str, Any]:
        """Get statistics for user sessions"""
        user_sessions = await self.get_user_sessions(user_id)

        total_sessions = len(user_sessions)
        total_documents = sum(session.get("document_count", 0) for session in user_sessions)

        # Calculate total conversations
        total_conversations = 0
        for session in user_sessions:
            session_key = f"{user_id}:{session['session_id']}"
            total_conversations += len(self.chat_history.get(session_key, []))

        return {
            "total_sessions": total_sessions,
            "total_documents": total_documents,
            "total_conversations": total_conversations,
            "active_sessions": total_sessions
        }
