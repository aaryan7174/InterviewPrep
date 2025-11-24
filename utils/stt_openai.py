"""
Speech-to-Text using OpenAI Whisper API (Cloud-based, reliable)
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class OpenAIWhisperSTT:
    """Speech-to-text using OpenAI Whisper API"""
    
    def __init__(self):
        """Initialize OpenAI Whisper API client"""
        self.api_key = os.getenv('OPENAI_API_KEY', '')
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables. Please add it to your .env file.")
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=self.api_key)
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text using OpenAI Whisper API
        
        Args:
            audio_bytes: Audio data as bytes
            language: Optional language code (e.g., 'en')
            
        Returns:
            Transcribed text
        """
        if not audio_bytes or len(audio_bytes) < 1000:
            return "Error: Audio data is too short or empty. Please record at least 1-2 seconds of audio."
        
        import tempfile
        import time
        import uuid
        
        tmp_path = None
        
        try:
            # Create temporary file
            temp_dir = tempfile.gettempdir()
            unique_id = str(uuid.uuid4())
            tmp_path = os.path.join(temp_dir, f"openai_audio_{unique_id}.wav")
            tmp_path = os.path.normpath(tmp_path)
            
            # Write audio bytes
            with open(tmp_path, 'wb') as f:
                f.write(audio_bytes)
                f.flush()
                os.fsync(f.fileno())
            
            time.sleep(0.1)
            
            # Verify file exists
            if not os.path.exists(tmp_path):
                return "Error: Temporary file could not be created."
            
            # Transcribe using OpenAI API
            with open(tmp_path, 'rb') as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language if language else None
                )
            
            text = transcript.text.strip()
            
            if not text:
                return "Error: Transcription returned empty result. Please try recording again with clearer audio."
            
            return text
            
        except Exception as e:
            error_msg = str(e)
            if "api_key" in error_msg.lower() or "authentication" in error_msg.lower():
                return "Error: Invalid OpenAI API key. Please check your .env file."
            elif "rate limit" in error_msg.lower():
                return "Error: Rate limit exceeded. Please wait a moment and try again."
            elif "file" in error_msg.lower():
                return "Error: Could not process audio file. Please try recording again."
            return f"Error transcribing audio: {error_msg}"
        finally:
            # Clean up
            if tmp_path:
                try:
                    time.sleep(0.2)
                    for attempt in range(3):
                        try:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)
                            break
                        except (PermissionError, OSError, FileNotFoundError):
                            if attempt < 2:
                                time.sleep(0.3)
                            pass
                except Exception:
                    pass

