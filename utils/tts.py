"""
Text-to-Speech using ElevenLabs or Coqui TTS
"""

import os
from typing import Optional
from dotenv import load_dotenv

load_dotenv()


class TextToSpeech:
    """Text-to-speech using ElevenLabs or Coqui TTS"""
    
    def __init__(self, provider: str = "elevenlabs"):
        """
        Initialize TTS provider
        
        Args:
            provider: 'elevenlabs' or 'coqui'
        """
        self.provider = provider.lower()
        self.elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY")
        self.elevenlabs_voice_id = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM")  # Default voice
        
        # Initialize coqui_available attribute (for fallback)
        self.coqui_available = False
        self.coqui_model = None
        
        if self.provider == "elevenlabs" and not self.elevenlabs_api_key:
            # Silently fallback to Coqui
            self.provider = "coqui"
        
        if self.provider == "coqui":
            self._init_coqui()
        else:
            # Try to initialize Coqui as fallback even if using ElevenLabs
            try:
                self._init_coqui()
            except:
                pass  # Coqui not available, that's okay
    
    def _init_coqui(self):
        """Initialize Coqui TTS"""
        try:
            from TTS.api import TTS
            self.coqui_model = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False)
            self.coqui_available = True
        except Exception as e:
            # Silently fail - Coqui is optional
            self.coqui_available = False
            self.coqui_model = None
    
    def synthesize(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """
        Synthesize speech from text
        
        Args:
            text: Text to convert to speech
            output_path: Optional output file path
            
        Returns:
            Path to generated audio file or None
        """
        if self.provider == "elevenlabs":
            return self._synthesize_elevenlabs(text, output_path)
        else:
            return self._synthesize_coqui(text, output_path)
    
    def _synthesize_elevenlabs(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """Synthesize using ElevenLabs"""
        try:
            try:
                from elevenlabs import generate, save, set_api_key
            except ImportError:
                # ElevenLabs not installed, fallback silently
                if self.coqui_available:
                    return self._synthesize_coqui(text, output_path)
                return None
            
            if not self.elevenlabs_api_key:
                # No API key, fallback silently
                if self.coqui_available:
                    return self._synthesize_coqui(text, output_path)
                return None
            
            set_api_key(self.elevenlabs_api_key)
            
            # Generate audio
            audio = generate(
                text=text,
                voice=self.elevenlabs_voice_id,
                model="eleven_monolingual_v1"
            )
            
            # Save to file
            if not output_path:
                import tempfile
                output_path = tempfile.mktemp(suffix=".mp3")
            
            save(audio, output_path)
            return output_path
        except Exception as e:
            # Silently fallback - don't spam errors
            if self.coqui_available:
                return self._synthesize_coqui(text, output_path)
            return None
    
    def _synthesize_coqui(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """Synthesize using Coqui TTS"""
        if not self.coqui_available or not self.coqui_model:
            return None
        
        try:
            if not output_path:
                import tempfile
                output_path = tempfile.mktemp(suffix=".wav")
            
            # Generate and save
            self.coqui_model.tts_to_file(text=text, file_path=output_path)
            return output_path
        except Exception:
            return None
    
    def synthesize_to_bytes(self, text: str) -> Optional[bytes]:
        """
        Synthesize speech and return as bytes
        
        Args:
            text: Text to convert to speech
            
        Returns:
            Audio data as bytes or None
        """
        audio_path = self.synthesize(text)
        if not audio_path or not os.path.exists(audio_path):
            return None
        
        try:
            with open(audio_path, 'rb') as f:
                audio_bytes = f.read()
            
            # Clean up temp file
            if audio_path.startswith('/tmp') or 'temp' in audio_path.lower():
                os.unlink(audio_path)
            
            return audio_bytes
        except Exception:
            return None

