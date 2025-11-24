"""
Speech-to-Text using Whisper (Optional - only used if API services unavailable)
"""

import os
import tempfile
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# Make whisper import optional - only import if needed
WHISPER_AVAILABLE = False
whisper = None

try:
    # Try importing whisper - handle any import errors gracefully
    import whisper
    # Verify it's actually the whisper module we want (not a conflicting file)
    if hasattr(whisper, 'load_model'):
        WHISPER_AVAILABLE = True
    else:
        WHISPER_AVAILABLE = False
        whisper = None
except (ImportError, AttributeError, TypeError, Exception) as e:
    # Any error importing whisper - just mark as unavailable
    WHISPER_AVAILABLE = False
    whisper = None


class SpeechToText:
    """Speech-to-text using OpenAI Whisper (optional fallback)"""
    
    def __init__(self, model_size: str = "base"):
        """
        Initialize Whisper model
        
        Args:
            model_size: Model size (tiny, base, small, medium, large)
        """
        if not WHISPER_AVAILABLE:
            raise ImportError(
                "Whisper is not installed. Install it with: pip install openai-whisper\n"
                "Or use free API services (Deepgram/AssemblyAI) by adding API keys to .env"
            )
        
        self.model_size = model_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model"""
        if not WHISPER_AVAILABLE:
            self.model = None
            return
            
        try:
            self.model = whisper.load_model(self.model_size)
        except Exception as e:
            print(f"Error loading Whisper model: {e}")
            print("Falling back to base model...")
            try:
                self.model = whisper.load_model("base")
            except Exception as e2:
                print(f"Error loading base model: {e2}")
                self.model = None
    
    def transcribe(self, audio_file_path: str, language: Optional[str] = None) -> str:
        """
        Transcribe audio file to text
        
        Args:
            audio_file_path: Path to audio file
            language: Optional language code (e.g., 'en', 'es')
            
        Returns:
            Transcribed text
        """
        if not self.model:
            return "Error: Whisper model not loaded. Please check your installation."
        
        # Normalize path for Windows
        audio_file_path = os.path.abspath(os.path.normpath(audio_file_path))
        
        # Verify file exists before attempting transcription
        if not os.path.exists(audio_file_path):
            return f"Error: Audio file not found. Please try recording again."
        
        # Verify file is readable
        if not os.access(audio_file_path, os.R_OK):
            return f"Error: Audio file is not readable. Please try recording again."
        
        try:
            # Transcribe with language detection if not specified
            if language:
                result = self.model.transcribe(audio_file_path, language=language)
            else:
                result = self.model.transcribe(audio_file_path)
            
            text = result.get("text", "").strip()
            return text if text else "Error: Transcription returned empty result. Please try recording again with clearer audio."
            
        except FileNotFoundError:
            return "Error: Audio file was not found. Please try recording again."
        except Exception as e:
            # Return a user-friendly error message
            error_msg = str(e)
            if "No such file" in error_msg or "cannot find" in error_msg.lower():
                return "Error: Audio file could not be accessed. Please try recording again."
            return f"Error transcribing audio: {error_msg}"
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text - robust Windows-compatible version
        
        Args:
            audio_bytes: Audio data as bytes
            language: Optional language code
            
        Returns:
            Transcribed text
        """
        if not self.model:
            return "Error: Whisper model not loaded. Please check your installation."
        
        # Validate audio bytes
        if not audio_bytes or len(audio_bytes) < 1000:
            return "Error: Audio data is too short or empty. Please record at least 1-2 seconds of audio."
        
        import tempfile
        import time
        import uuid
        
        tmp_path = None
        
        try:
            # Create a unique filename in temp directory
            temp_dir = tempfile.gettempdir()
            unique_id = str(uuid.uuid4())
            tmp_path = os.path.join(temp_dir, f"whisper_audio_{unique_id}.wav")
            
            # Normalize path for Windows
            tmp_path = os.path.normpath(tmp_path)
            
            # Write audio bytes directly to file
            with open(tmp_path, 'wb') as f:
                f.write(audio_bytes)
                f.flush()
                os.fsync(f.fileno())  # Force write to disk
            
            # Wait for file system to sync
            time.sleep(0.2)
            
            # Verify file exists and has content
            if not os.path.exists(tmp_path):
                return "Error: Temporary file could not be created. Please try again."
            
            # Check file size
            file_size = os.path.getsize(tmp_path)
            if file_size < 1000:
                return "Error: Audio file is too small. Please record at least 1-2 seconds of audio."
            
            # Transcribe using Whisper
            result = self.transcribe(tmp_path, language)
            
            # Check if result is empty or just whitespace
            if not result or not result.strip():
                return "Error: Transcription returned empty result. The audio might be too quiet, contain no speech, or be in an unsupported format. Please try recording again with clearer audio."
            
            return result
            
        except FileNotFoundError:
            return "Error: Could not access audio file. Please try recording again."
        except PermissionError:
            return "Error: Permission denied accessing audio file. Please try again."
        except Exception as e:
            error_msg = str(e)
            # Don't expose technical errors to user
            if "file" in error_msg.lower():
                return "Error: Could not process audio file. Please try recording again."
            return f"Error transcribing audio: {error_msg}"
        finally:
            # Clean up temporary file
            if tmp_path:
                try:
                    # Wait for file to be released
                    time.sleep(0.3)
                    # Try to delete
                    for attempt in range(5):
                        try:
                            if os.path.exists(tmp_path):
                                os.remove(tmp_path)
                            break
                        except (PermissionError, OSError, FileNotFoundError):
                            if attempt < 4:
                                time.sleep(0.5)
                            # If we can't delete, that's okay - system will clean it up
                            pass
                except Exception:
                    # Ignore cleanup errors
                    pass
    
    def detect_language(self, audio_file_path: str) -> Optional[str]:
        """
        Detect language of audio file
        
        Args:
            audio_file_path: Path to audio file
            
        Returns:
            Language code or None
        """
        if not self.model:
            return None
        
        try:
            # Load audio and detect language
            audio = whisper.load_audio(audio_file_path)
            audio = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio).to(self.model.device)
            
            # Detect language
            _, probs = self.model.detect_language(mel)
            detected_language = max(probs, key=probs.get)
            
            return detected_language
        except Exception as e:
            print(f"Error detecting language: {e}")
            return None

