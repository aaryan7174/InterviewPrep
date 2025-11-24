"""
State Manager for Interview Sessions
Handles conversation state persistence and retrieval using ChromaDB
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()


class StateManager:
    """Manages interview session state using ChromaDB"""
    
    def __init__(self, persist_directory: Optional[str] = None):
        """
        Initialize the state manager with ChromaDB
        
        Args:
            persist_directory: Directory to persist ChromaDB data
        """
        if persist_directory is None:
            persist_directory = os.getenv(
                "CHROMA_PERSIST_DIRECTORY", 
                "./memory/chroma_store"
            )
        
        # Ensure directory exists
        os.makedirs(persist_directory, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Collection for interview sessions
        self.sessions_collection = self.client.get_or_create_collection(
            name="interview_sessions",
            metadata={"description": "Stores interview session data"}
        )
        
        # Collection for conversation history
        self.conversations_collection = self.client.get_or_create_collection(
            name="conversation_history",
            metadata={"description": "Stores conversation messages"}
        )
    
    def create_session(self, session_id: str, role: str, metadata: Optional[Dict] = None) -> bool:
        """
        Create a new interview session
        
        Args:
            session_id: Unique session identifier
            role: Interview role (e.g., "Software Engineer")
            metadata: Additional session metadata
            
        Returns:
            True if successful
        """
        session_data = {
            "session_id": session_id,
            "role": role,
            "created_at": datetime.now().isoformat(),
            "status": "active",
            "metadata": metadata or {}
        }
        
        try:
            self.sessions_collection.add(
                ids=[session_id],
                documents=[json.dumps(session_data)],
                metadatas=[{
                    "role": role,
                    "status": "active",
                    "created_at": session_data["created_at"]
                }]
            )
            return True
        except Exception as e:
            print(f"Error creating session: {e}")
            return False
    
    def add_message(self, session_id: str, role: str, content: str, metadata: Optional[Dict] = None) -> bool:
        """
        Add a message to conversation history
        
        Args:
            session_id: Session identifier
            role: Message role ("user" or "assistant")
            content: Message content
            metadata: Additional message metadata
            
        Returns:
            True if successful
        """
        message_id = f"{session_id}_{datetime.now().timestamp()}"
        message_data = {
            "session_id": session_id,
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        try:
            self.conversations_collection.add(
                ids=[message_id],
                documents=[json.dumps(message_data)],
                metadatas={
                    "session_id": session_id,
                    "role": role,
                    "timestamp": message_data["timestamp"]
                }
            )
            return True
        except Exception as e:
            print(f"Error adding message: {e}")
            return False
    
    def get_conversation_history(self, session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieve conversation history for a session
        
        Args:
            session_id: Session identifier
            limit: Maximum number of messages to retrieve
            
        Returns:
            List of message dictionaries
        """
        try:
            results = self.conversations_collection.get(
                where={"session_id": session_id},
                limit=limit
            )
            
            messages = []
            for doc, metadata in zip(results["documents"], results["metadatas"]):
                message_data = json.loads(doc)
                messages.append(message_data)
            
            # Sort by timestamp
            messages.sort(key=lambda x: x.get("timestamp", ""))
            return messages
        except Exception as e:
            print(f"Error retrieving conversation history: {e}")
            return []
    
    def update_session_status(self, session_id: str, status: str, metadata: Optional[Dict] = None) -> bool:
        """
        Update session status
        
        Args:
            session_id: Session identifier
            status: New status (e.g., "completed", "active")
            metadata: Additional metadata to update
            
        Returns:
            True if successful
        """
        try:
            # Get existing session
            results = self.sessions_collection.get(ids=[session_id])
            if not results["ids"]:
                return False
            
            # Parse existing data
            existing_data = json.loads(results["documents"][0])
            existing_data["status"] = status
            existing_data["updated_at"] = datetime.now().isoformat()
            
            if metadata:
                existing_data["metadata"].update(metadata)
            
            # Update
            self.sessions_collection.update(
                ids=[session_id],
                documents=[json.dumps(existing_data)],
                metadatas=[{
                    "role": existing_data.get("role", ""),
                    "status": status,
                    "created_at": existing_data.get("created_at", ""),
                    "updated_at": existing_data["updated_at"]
                }]
            )
            return True
        except Exception as e:
            print(f"Error updating session: {e}")
            return False
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get session data
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session data dictionary or None
        """
        try:
            results = self.sessions_collection.get(ids=[session_id])
            if not results["ids"]:
                return None
            
            return json.loads(results["documents"][0])
        except Exception as e:
            print(f"Error getting session: {e}")
            return None
    
    def clear_session(self, session_id: str) -> bool:
        """
        Clear all data for a session
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        try:
            # Delete conversation messages
            results = self.conversations_collection.get(
                where={"session_id": session_id}
            )
            if results["ids"]:
                self.conversations_collection.delete(ids=results["ids"])
            
            # Delete session
            self.sessions_collection.delete(ids=[session_id])
            return True
        except Exception as e:
            print(f"Error clearing session: {e}")
            return False


