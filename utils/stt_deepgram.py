"""
Speech-to-Text using Deepgram API (FREE tier available)
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class DeepgramSTT:
    """Speech-to-text using Deepgram API (FREE tier)"""
    
    def __init__(self):
        """Initialize Deepgram API client"""
        self.api_key = os.getenv('DEEPGRAM_API_KEY', '')
        if not self.api_key:
            # Deepgram requires API key, but free tier is generous
            raise ValueError("DEEPGRAM_API_KEY not found. Get a free key at https://console.deepgram.com/")
        
        self.base_url = "https://api.deepgram.com/v1/listen"
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text using Deepgram API
        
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
            
            headers = {
                "Authorization": f"Token {self.api_key}",
                "Content-Type": "audio/wav"
            }
            
            params = {
                "model": "nova-2",
                "language": language if language else "en",
                "punctuate": "true",
                "diarize": "false"
            }
            
            response = requests.post(
                self.base_url,
                headers=headers,
                params=params,
                data=audio_bytes,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                # Extract text from Deepgram response
                if "results" in result and "channels" in result["results"]:
                    transcripts = result["results"]["channels"][0].get("alternatives", [])
                    if transcripts and "transcript" in transcripts[0]:
                        text = transcripts[0]["transcript"].strip()
                        if text:
                            return text
                
                return "Error: Transcription returned empty result. Please try recording again."
            
            elif response.status_code == 401:
                return "Error: Invalid Deepgram API key. Please check your .env file."
            elif response.status_code == 429:
                return "Error: Rate limit exceeded. Please wait a moment and try again."
            else:
                error_msg = response.text[:200] if response.text else "Unknown error"
                return f"Error: Deepgram API error (status {response.status_code}): {error_msg}"
            
        except requests.exceptions.Timeout:
            return "Error: Request timed out. Please try again."
        except requests.exceptions.RequestException as e:
            return f"Error: Network error - {str(e)}"
        except Exception as e:
            return f"Error transcribing audio: {str(e)}"

