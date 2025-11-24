"""
Speech-to-Text using AssemblyAI API (FREE tier available)
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class AssemblyAISTT:
    """Speech-to-text using AssemblyAI API (FREE tier)"""
    
    def __init__(self):
        """Initialize AssemblyAI API client"""
        self.api_key = os.getenv('ASSEMBLYAI_API_KEY', '')
        if not self.api_key:
            # Try without API key (may work for limited free usage)
            self.api_key = None
        
        self.base_url = "https://api.assemblyai.com/v2"
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text using AssemblyAI API
        
        Args:
            audio_bytes: Audio data as bytes
            language: Optional language code (e.g., 'en')
            
        Returns:
            Transcribed text
        """
        if not audio_bytes or len(audio_bytes) < 1000:
            return "Error: Audio data is too short or empty. Please record at least 1-2 seconds of audio."
        
        try:
            import requests
            import time
            
            # Step 1: Upload audio file
            upload_url = f"{self.base_url}/upload"
            headers = {}
            if self.api_key:
                headers["authorization"] = self.api_key
            
            upload_response = requests.post(
                upload_url,
                headers=headers,
                data=audio_bytes,
                timeout=30
            )
            
            if upload_response.status_code != 200:
                # Try without API key (public endpoint)
                upload_response = requests.post(
                    upload_url,
                    data=audio_bytes,
                    timeout=30
                )
            
            if upload_response.status_code != 200:
                return f"Error: Could not upload audio. Status: {upload_response.status_code}"
            
            audio_url = upload_response.json().get("upload_url")
            if not audio_url:
                return "Error: Could not get upload URL from AssemblyAI."
            
            # Step 2: Start transcription
            transcript_url = f"{self.base_url}/transcript"
            transcript_data = {
                "audio_url": audio_url,
                "language_code": language if language else "en"
            }
            
            transcript_response = requests.post(
                transcript_url,
                headers=headers if self.api_key else {},
                json=transcript_data,
                timeout=30
            )
            
            if transcript_response.status_code != 200:
                return f"Error: Could not start transcription. Status: {transcript_response.status_code}"
            
            transcript_id = transcript_response.json().get("id")
            if not transcript_id:
                return "Error: Could not get transcript ID."
            
            # Step 3: Poll for results
            polling_url = f"{self.base_url}/transcript/{transcript_id}"
            max_attempts = 30
            for attempt in range(max_attempts):
                polling_response = requests.get(
                    polling_url,
                    headers=headers if self.api_key else {},
                    timeout=30
                )
                
                if polling_response.status_code != 200:
                    return f"Error: Could not get transcript status. Status: {polling_response.status_code}"
                
                status = polling_response.json().get("status")
                
                if status == "completed":
                    text = polling_response.json().get("text", "").strip()
                    if text:
                        return text
                    else:
                        return "Error: Transcription returned empty result. Please try recording again."
                
                elif status == "error":
                    error_msg = polling_response.json().get("error", "Unknown error")
                    return f"Error: Transcription failed - {error_msg}"
                
                # Wait before next poll
                time.sleep(1)
            
            return "Error: Transcription timed out. Please try again."
            
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Please try again."
        except requests.exceptions.RequestException as e:
            return f"Error: Network error - {str(e)}"
        except Exception as e:
            return f"Error transcribing audio: {str(e)}"

