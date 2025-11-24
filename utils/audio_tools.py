"""
Audio processing utilities
"""

import os
import wave
import pyaudio
import tempfile
from typing import Optional, Tuple, Dict
import numpy as np


class AudioRecorder:
    """Record audio from microphone"""
    
    def __init__(self, sample_rate: int = 16000, channels: int = 1, chunk_size: int = 1024):
        """
        Initialize audio recorder
        
        Args:
            sample_rate: Sample rate in Hz
            channels: Number of audio channels
            chunk_size: Chunk size for recording
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = pyaudio.paInt16
        self.audio = None
    
    def record(self, duration: float, output_path: Optional[str] = None) -> str:
        """
        Record audio for specified duration
        
        Args:
            duration: Recording duration in seconds
            output_path: Optional output file path
            
        Returns:
            Path to recorded audio file
        """
        if not output_path:
            output_path = tempfile.mktemp(suffix=".wav")
        
        try:
            self.audio = pyaudio.PyAudio()
            
            # Open stream
            stream = self.audio.open(
                format=self.audio_format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            frames = []
            
            # Record
            for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
                data = stream.read(self.chunk_size)
                frames.append(data)
            
            # Stop and close stream
            stream.stop_stream()
            stream.close()
            self.audio.terminate()
            
            # Save to file
            wf = wave.open(output_path, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(self.audio_format))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(frames))
            wf.close()
            
            return output_path
        except Exception as e:
            print(f"Error recording audio: {e}")
            if self.audio:
                self.audio.terminate()
            raise
    
    def record_until_stop(self, output_path: Optional[str] = None) -> str:
        """
        Record audio until manually stopped (for Streamlit)
        Note: This is a simplified version. In Streamlit, use st.audio_recorder
        
        Args:
            output_path: Optional output file path
            
        Returns:
            Path to recorded audio file
        """
        # For Streamlit integration, use st.audio_recorder component
        # This is a placeholder for non-Streamlit usage
        return self.record(duration=5.0, output_path=output_path)


def convert_audio_format(input_path: str, output_path: str, 
                        target_format: str = "wav") -> bool:
    """
    Convert audio file to target format
    
    Args:
        input_path: Input audio file path
        output_path: Output audio file path
        target_format: Target format (wav, mp3, etc.)
        
    Returns:
        True if successful
    """
    try:
        from pydub import AudioSegment
        
        # Load audio
        audio = AudioSegment.from_file(input_path)
        
        # Export to target format
        audio.export(output_path, format=target_format)
        return True
    except Exception as e:
        print(f"Error converting audio: {e}")
        return False


def normalize_audio(audio_path: str, output_path: Optional[str] = None) -> str:
    """
    Normalize audio volume
    
    Args:
        audio_path: Input audio file path
        output_path: Optional output file path
        
    Returns:
        Path to normalized audio file
    """
    try:
        from pydub import AudioSegment
        
        if not output_path:
            output_path = tempfile.mktemp(suffix=".wav")
        
        # Load and normalize
        audio = AudioSegment.from_file(audio_path)
        normalized = audio.normalize()
        normalized.export(output_path, format="wav")
        
        return output_path
    except Exception as e:
        print(f"Error normalizing audio: {e}")
        return audio_path  # Return original if normalization fails


def get_audio_info(audio_path: str) -> Optional[Dict]:
    """
    Get audio file information
    
    Args:
        audio_path: Path to audio file
        
    Returns:
        Dictionary with audio info or None
    """
    try:
        from pydub import AudioSegment
        
        audio = AudioSegment.from_file(audio_path)
        
        return {
            "duration": len(audio) / 1000.0,  # seconds
            "sample_rate": audio.frame_rate,
            "channels": audio.channels,
            "bit_depth": audio.sample_width * 8,
            "format": os.path.splitext(audio_path)[1][1:].lower()
        }
    except Exception as e:
        print(f"Error getting audio info: {e}")
        return None

