"""
Speech-to-Text using Hugging Face (Free & Reliable)
Uses Hugging Face's Whisper models via transformers or Inference API
"""

import os
import tempfile
import time
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class HuggingFaceSTT:
    """Speech-to-text using Hugging Face Whisper models"""
    
    def __init__(self, use_api: bool = True, model_name: str = "openai/whisper-base"):
        """
        Initialize Hugging Face STT
        
        Args:
            use_api: Use Hugging Face Inference API (free, no local model)
            model_name: Model name if using local model
        """
        self.use_api = use_api
        self.model_name = model_name
        self.model = None
        self.processor = None
        
        if not use_api:
            self._load_local_model()
    
    def _load_local_model(self):
        """Load local Hugging Face model"""
        try:
            from transformers import WhisperProcessor, WhisperForConditionalGeneration
            import torch
            
            print("Loading Hugging Face Whisper model (this may take a moment)...")
            self.processor = WhisperProcessor.from_pretrained(self.model_name)
            self.model = WhisperForConditionalGeneration.from_pretrained(self.model_name)
            
            # Use CPU if CUDA not available
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = self.model.to(device)
            print(f"Model loaded on {device}")
        except Exception as e:
            print(f"Error loading local model: {e}")
            print("Falling back to API mode...")
            self.use_api = True
    
    def transcribe_bytes(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """
        Transcribe audio bytes to text
        
        Args:
            audio_bytes: Audio data as bytes
            language: Optional language code (e.g., 'en')
            
        Returns:
            Transcribed text
        """
        if self.use_api:
            return self._transcribe_via_api(audio_bytes, language)
        else:
            return self._transcribe_local(audio_bytes, language)
    
    def _transcribe_via_api(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """Transcribe using Hugging Face Inference API (FREE)"""
        try:
            import requests
            
            # Updated Hugging Face API endpoint (new router-based endpoint)
            # Try multiple Whisper model endpoints (in order of preference)
            # New format: https://router.huggingface.co/hf-inference/{model_name}
            models = [
                "openai/whisper-small",
                "openai/whisper-base",
                "openai/whisper-tiny",
            ]
            
            # Generate endpoint combinations - try new router endpoint first, then legacy
            api_endpoints = []
            # New router endpoint format
            for model in models:
                api_endpoints.append(f"https://router.huggingface.co/hf-inference/{model}")
            # Legacy endpoint format (may still work for some models)
            for model in models:
                api_endpoints.append(f"https://api-inference.huggingface.co/models/{model}")
            
            # Prepare headers
            api_key = os.getenv('HUGGINGFACE_API_KEY', '')
            headers = {}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            
            # Set content type for audio
            headers["Content-Type"] = "audio/wav"
            
            # Try each endpoint until one works
            last_error = None
            for API_URL in api_endpoints:
                try:
                    # Send audio bytes
                    response = requests.post(
                        API_URL, 
                        headers=headers, 
                        data=audio_bytes, 
                        timeout=60  # Longer timeout for model loading
                    )
                    
                    # Handle response
                    if response.status_code == 200:
                        result = response.json()
                        # Handle different response formats
                        if isinstance(result, dict):
                            text = result.get("text", "")
                            if text:
                                return text.strip()
                            # Sometimes it's nested
                            if "transcription" in result:
                                return str(result["transcription"]).strip()
                        elif isinstance(result, str):
                            return result.strip()
                        else:
                            return str(result).strip()
                            
                    elif response.status_code == 503:
                        # Model is loading, wait and retry
                        error_msg = response.json().get("error", "Model is loading")
                        return f"Model is loading. Please wait 10-20 seconds and try again. ({error_msg})"
                        
                    elif response.status_code == 429:
                        return "Rate limit exceeded. Please wait a moment and try again."
                        
                    elif response.status_code == 410:
                        # Endpoint is gone, try next one
                        last_error = f"Endpoint {API_URL} is no longer available (410). Trying alternative..."
                        continue
                        
                    elif response.status_code == 400:
                        error_detail = response.text
                        return f"Bad request. Audio format might be invalid. Error: {error_detail[:100]}"
                        
                    else:
                        # For other errors, try next endpoint
                        last_error = f"API error (status {response.status_code})"
                        continue
                        
                except requests.exceptions.RequestException as e:
                    # Network error on this endpoint, try next
                    last_error = f"Network error: {str(e)}"
                    continue
            
            # If all endpoints failed, return error
            if last_error:
                return f"All Hugging Face API endpoints failed. Last error: {last_error}. Please try using local model or text input."
            else:
                return "Failed to connect to Hugging Face API. Please try using local model or text input."
                    
        except requests.exceptions.Timeout:
            return "Request timed out. The model might be loading. Please try again in 30 seconds."
        except requests.exceptions.RequestException as e:
            return f"Network error: {str(e)}"
        except Exception as e:
            return f"Error with Hugging Face API: {str(e)}"
    
    def _transcribe_local(self, audio_bytes: bytes, language: Optional[str] = None) -> str:
        """Transcribe using local Hugging Face model"""
        if not self.model or not self.processor:
            return "Error: Model not loaded"
        
        try:
            import torch
            import librosa
            import numpy as np
            
            # Save audio to temp file
            import tempfile as tf
            fd, tmp_path = tf.mkstemp(suffix=".wav", dir=tf.gettempdir())
            
            try:
                with os.fdopen(fd, 'wb') as temp_file:
                    temp_file.write(audio_bytes)
                    temp_file.flush()
                
                tmp_path = os.path.normpath(tmp_path)
                
                # Load audio
                audio, sr = librosa.load(tmp_path, sr=16000)
                
                # Process
                inputs = self.processor(audio, sampling_rate=16000, return_tensors="pt")
                
                # Generate
                device = next(self.model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    generated_ids = self.model.generate(**inputs)
                
                # Decode
                transcription = self.processor.batch_decode(
                    generated_ids, 
                    skip_special_tokens=True
                )[0]
                
                return transcription.strip()
                
            finally:
                # Clean up
                try:
                    if os.path.exists(tmp_path):
                        time.sleep(0.2)
                        os.unlink(tmp_path)
                except:
                    pass
                    
        except Exception as e:
            return f"Error transcribing: {str(e)}"
    
    def transcribe_file(self, audio_file_path: str, language: Optional[str] = None) -> str:
        """
        Transcribe audio file to text
        
        Args:
            audio_file_path: Path to audio file
            language: Optional language code
            
        Returns:
            Transcribed text
        """
        try:
            with open(audio_file_path, 'rb') as f:
                audio_bytes = f.read()
            return self.transcribe_bytes(audio_bytes, language)
        except Exception as e:
            return f"Error reading file: {str(e)}"

