"""
AI Interview Partner - Main Streamlit Application
"""

import streamlit as st
import os
import uuid
from datetime import datetime
from typing import Dict, List, Optional
import tempfile

# Import our modules
from agent.interview_agent import InterviewAgent
from agent.evaluator import InterviewEvaluator
from agent.state_manager import StateManager

# Make SpeechToText import optional (only needed if APIs fail)
# This prevents errors if whisper is not installed or has conflicts
try:
    from utils.stt import SpeechToText
    SPEECH_TO_TEXT_AVAILABLE = True
except (ImportError, AttributeError, TypeError, Exception) as e:
    # Whisper not available or any other import error - that's okay, we'll use APIs
    SpeechToText = None
    SPEECH_TO_TEXT_AVAILABLE = False

from utils.tts import TextToSpeech
from utils.export_pdf import PDFExporter

# Page configuration
st.set_page_config(
    page_title="AI Interview Partner",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "interview_started" not in st.session_state:
    st.session_state.interview_started = False

if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "current_role" not in st.session_state:
    st.session_state.current_role = None

if "interview_agent" not in st.session_state:
    st.session_state.interview_agent = None

if "state_manager" not in st.session_state:
    st.session_state.state_manager = StateManager()

if "evaluator" not in st.session_state:
    st.session_state.evaluator = InterviewEvaluator()

if "stt" not in st.session_state:
    # Try FREE API options first (most reliable):
    # 1. Deepgram API (FREE tier - most reliable)
    # 2. AssemblyAI API (FREE tier)
    # 3. Hugging Face API (FREE with API key)
    # 4. Local Whisper (FREE, but can have file issues)
    # 5. OpenAI Whisper API (only if all free options fail - costs money)
    
    # Try Deepgram API first (FREE tier, very reliable)
    try:
        from utils.stt_deepgram import DeepgramSTT
        st.session_state.stt = DeepgramSTT()
        st.session_state.stt_type = "deepgram"
        st.session_state.stt_whisper_fallback = None
    except (ValueError, ImportError) as e:
        # Try AssemblyAI API (FREE tier)
        try:
            from utils.stt_assemblyai import AssemblyAISTT
            st.session_state.stt = AssemblyAISTT()
            st.session_state.stt_type = "assemblyai"
            st.session_state.stt_whisper_fallback = None
        except Exception as e2:
            # Try Hugging Face API (FREE)
            try:
                from utils.stt_huggingface import HuggingFaceSTT
                st.session_state.stt = HuggingFaceSTT(use_api=True)
                st.session_state.stt_type = "huggingface"
                st.session_state.stt_whisper_fallback = None
            except Exception as e3:
                # Try local Whisper (FREE, but can have file issues) - only if available
                if SPEECH_TO_TEXT_AVAILABLE:
                    try:
                        st.session_state.stt = SpeechToText()
                        st.session_state.stt_type = "whisper"
                        st.session_state.stt_whisper_fallback = None
                    except Exception as e4:
                        pass
                
                # If still no STT, set to None (user can use text input)
                if not st.session_state.stt:
                    st.session_state.stt = None
                    st.session_state.stt_type = None
                    st.session_state.stt_whisper_fallback = None

if "tts" not in st.session_state:
    try:
        st.session_state.tts = TextToSpeech()
    except Exception as e:
        st.session_state.tts = None
        st.warning(f"Text-to-speech initialization failed: {e}")

if "evaluation" not in st.session_state:
    st.session_state.evaluation = None

if "pdf_exporter" not in st.session_state:
    st.session_state.pdf_exporter = PDFExporter()

if "voice_input_active" not in st.session_state:
    st.session_state.voice_input_active = False


def initialize_interview(role: str):
    """Initialize interview session"""
    try:
        agent = InterviewAgent(st.session_state.state_manager)
        initial_question = agent.start_interview(st.session_state.session_id, role)
        
        st.session_state.interview_agent = agent
        st.session_state.interview_started = True
        st.session_state.current_role = role
        st.session_state.conversation_history = [
            {"role": "assistant", "content": initial_question}
        ]
        
        return True
    except Exception as e:
        st.error(f"Error initializing interview: {e}")
        return False


def process_user_response(user_input: str):
    """Process user response and get next question with comprehensive error handling"""
    # Edge case: No interview agent
    if not st.session_state.interview_agent:
        st.error("Error: Interview session not initialized. Please start an interview first.")
        return
    
    # Edge case: Empty or invalid input
    if not user_input or not user_input.strip():
        st.warning("⚠️ Please provide a non-empty response.")
        return
    
    # Edge case: Input too long (prevent abuse)
    if len(user_input) > 10000:  # 10k character limit
        st.error("Error: Response is too long. Please keep it under 10,000 characters.")
        return
    
    try:
        next_question, metadata = st.session_state.interview_agent.process_response(
            st.session_state.session_id,
            user_input.strip(),
            st.session_state.conversation_history
        )
        
        # Edge case: Empty response from agent
        if not next_question or not next_question.strip():
            st.error("Error: Received empty response from interview agent. Please try again.")
            return
        
        # Add to conversation history
        st.session_state.conversation_history.append({
            "role": "user",
            "content": user_input.strip()
        })
        st.session_state.conversation_history.append({
            "role": "assistant",
            "content": next_question.strip()
        })
        
        # Store metadata for display
        if metadata and "user_type" in metadata:
            st.session_state.last_user_type = metadata["user_type"]
        
    except Exception as e:
        error_msg = str(e)
        if "api" in error_msg.lower() and "key" in error_msg.lower():
            st.error("Error: API key issue. Please check your .env file configuration.")
        elif "timeout" in error_msg.lower():
            st.error("Error: Request timed out. Please try again.")
        elif "connection" in error_msg.lower() or "network" in error_msg.lower():
            st.error("Error: Network connection issue. Please check your internet connection.")
        else:
            st.error(f"Error processing response: {error_msg[:200]}")


def end_interview():
    """End interview and generate evaluation"""
    if not st.session_state.interview_agent:
        return
    
    try:
        # End session
        st.session_state.interview_agent.end_interview(st.session_state.session_id)
        
        # Generate evaluation
        evaluation = st.session_state.evaluator.evaluate_interview(
            st.session_state.conversation_history,
            st.session_state.current_role or "Unknown"
        )
        
        st.session_state.evaluation = evaluation
        st.session_state.interview_started = False
        
        st.success("Interview completed! Scroll down to see your feedback.")
        
    except Exception as e:
        st.error(f"Error ending interview: {e}")


def transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe audio to text using available STT service with comprehensive error handling"""
    # Edge case: No STT service available
    if not st.session_state.stt:
        return "Error: Speech-to-text not available. Please use text input instead."
    
    # Edge case: Empty or invalid audio bytes
    if not audio_bytes:
        return "Error: No audio data received. Please record again."
    
    if len(audio_bytes) < 1000:  # Less than ~1KB is likely empty/invalid
        return "Error: Audio recording is too short. Please record at least 2-3 seconds of clear speech."
    
    # Edge case: Audio too large (likely corrupted)
    if len(audio_bytes) > 10 * 1024 * 1024:  # 10MB limit
        return "Error: Audio file is too large. Please record a shorter clip."
    
    try:
        stt_type = st.session_state.get("stt_type", "whisper")
        
        if stt_type == "deepgram" or stt_type == "assemblyai":
            # Use free API (Deepgram or AssemblyAI) - most reliable
            text = st.session_state.stt.transcribe_bytes(audio_bytes)
            if text and not text.startswith("Error") and text.strip():
                return text
            elif text and text.startswith("Error"):
                # API error - try fallback
                if st.session_state.get("stt_whisper_fallback") is None:
                    try:
                        # Try other free APIs as fallback
                        if stt_type == "deepgram":
                            from utils.stt_assemblyai import AssemblyAISTT
                            st.session_state.stt_whisper_fallback = AssemblyAISTT()
                        else:
                            from utils.stt_deepgram import DeepgramSTT
                            st.session_state.stt_whisper_fallback = DeepgramSTT()
                    except:
                        try:
                            from utils.stt_huggingface import HuggingFaceSTT
                            st.session_state.stt_whisper_fallback = HuggingFaceSTT(use_api=True)
                        except:
                            pass
                
                if st.session_state.get("stt_whisper_fallback"):
                    try:
                        fallback_text = st.session_state.stt_whisper_fallback.transcribe_bytes(audio_bytes)
                        if fallback_text and not fallback_text.startswith("Error") and fallback_text.strip():
                            return fallback_text
                    except:
                        pass
                
                return text
            else:
                return "Transcription returned empty result. Please try recording again with clearer audio."
        elif stt_type == "openai":
            # Use OpenAI Whisper API (but fallback to free options if quota exceeded)
            text = st.session_state.stt.transcribe_bytes(audio_bytes)
            if text and not text.startswith("Error") and text.strip():
                return text
            elif text and text.startswith("Error"):
                # Check if it's a quota/billing error - switch to free options
                if "quota" in text.lower() or "billing" in text.lower() or "insufficient_quota" in text.lower() or "429" in text:
                    # Try free APIs as fallback
                    if st.session_state.get("stt_whisper_fallback") is None:
                        # Try Deepgram first
                        try:
                            from utils.stt_deepgram import DeepgramSTT
                            st.session_state.stt_whisper_fallback = DeepgramSTT()
                            st.session_state.stt = st.session_state.stt_whisper_fallback
                            st.session_state.stt_type = "deepgram"
                            # Retry with Deepgram
                            return st.session_state.stt.transcribe_bytes(audio_bytes)
                        except:
                            # Try AssemblyAI
                            try:
                                from utils.stt_assemblyai import AssemblyAISTT
                                st.session_state.stt_whisper_fallback = AssemblyAISTT()
                                st.session_state.stt = st.session_state.stt_whisper_fallback
                                st.session_state.stt_type = "assemblyai"
                                # Retry with AssemblyAI
                                return st.session_state.stt.transcribe_bytes(audio_bytes)
                            except:
                                # Try Hugging Face API (FREE)
                                try:
                                    from utils.stt_huggingface import HuggingFaceSTT
                                    st.session_state.stt = HuggingFaceSTT(use_api=True)
                                    st.session_state.stt_type = "huggingface"
                                    st.session_state.stt_whisper_fallback = None
                                    # Retry with Hugging Face
                                    return st.session_state.stt.transcribe_bytes(audio_bytes)
                                except:
                                    pass
                    
                    if st.session_state.get("stt_whisper_fallback"):
                        try:
                            whisper_text = st.session_state.stt_whisper_fallback.transcribe_bytes(audio_bytes)
                            if whisper_text and not whisper_text.startswith("Error") and whisper_text.strip():
                                st.session_state.stt = st.session_state.stt_whisper_fallback
                                st.session_state.stt_type = "whisper"
                                return whisper_text
                        except:
                            pass
                
                # Try fallback to free APIs
                if st.session_state.get("stt_whisper_fallback") is None:
                    # Try Deepgram
                    try:
                        from utils.stt_deepgram import DeepgramSTT
                        st.session_state.stt_whisper_fallback = DeepgramSTT()
                    except:
                        # Try AssemblyAI
                        try:
                            from utils.stt_assemblyai import AssemblyAISTT
                            st.session_state.stt_whisper_fallback = AssemblyAISTT()
                        except:
                            # Try Hugging Face
                            try:
                                from utils.stt_huggingface import HuggingFaceSTT
                                st.session_state.stt_whisper_fallback = HuggingFaceSTT(use_api=True)
                            except:
                                pass
                
                if st.session_state.get("stt_whisper_fallback"):
                    try:
                        fallback_text = st.session_state.stt_whisper_fallback.transcribe_bytes(audio_bytes)
                        if fallback_text and not fallback_text.startswith("Error") and fallback_text.strip():
                            return fallback_text
                    except:
                        pass
                return text
            else:
                return "Transcription returned empty result. Please try recording again with clearer audio."
        elif stt_type == "huggingface":
            # Use Hugging Face STT
            text = st.session_state.stt.transcribe_bytes(audio_bytes)
            
            # Check if it's an error message
            if text and (text.startswith("Error") or text.startswith("Model is loading") or 
                        text.startswith("Rate limit") or "410" in text or 
                        "no longer available" in text.lower() or "All Hugging Face API endpoints failed" in text):
                # Try fallback to free APIs
                if st.session_state.get("stt_whisper_fallback") is None:
                    # Try Deepgram
                    try:
                        from utils.stt_deepgram import DeepgramSTT
                        st.session_state.stt_whisper_fallback = DeepgramSTT()
                    except:
                        # Try AssemblyAI
                        try:
                            from utils.stt_assemblyai import AssemblyAISTT
                            st.session_state.stt_whisper_fallback = AssemblyAISTT()
                        except:
                            # Try Hugging Face
                            try:
                                from utils.stt_huggingface import HuggingFaceSTT
                                st.session_state.stt_whisper_fallback = HuggingFaceSTT(use_api=True)
                            except Exception as e:
                                return f"{text} (All free API fallbacks unavailable)"
                
                if st.session_state.get("stt_whisper_fallback"):
                    # Try Whisper as fallback
                    try:
                        whisper_text = st.session_state.stt_whisper_fallback.transcribe_bytes(audio_bytes)
                        if whisper_text and not whisper_text.startswith("Error") and whisper_text.strip():
                            # Successfully used Whisper fallback
                            return whisper_text
                    except Exception as e:
                        # Whisper fallback failed too
                        return f"{text} (Whisper fallback failed: {str(e)})"
                
                return text  # Return the Hugging Face error message
            elif text and text.strip():
                return text
            else:
                # Empty result - try free API fallbacks
                if st.session_state.get("stt_whisper_fallback") is None:
                    # Try Deepgram
                    try:
                        from utils.stt_deepgram import DeepgramSTT
                        st.session_state.stt_whisper_fallback = DeepgramSTT()
                    except:
                        # Try AssemblyAI
                        try:
                            from utils.stt_assemblyai import AssemblyAISTT
                            st.session_state.stt_whisper_fallback = AssemblyAISTT()
                        except:
                            # Try Hugging Face
                            try:
                                from utils.stt_huggingface import HuggingFaceSTT
                                st.session_state.stt_whisper_fallback = HuggingFaceSTT(use_api=True)
                            except:
                                pass
                
                if st.session_state.get("stt_whisper_fallback"):
                    try:
                        fallback_text = st.session_state.stt_whisper_fallback.transcribe_bytes(audio_bytes)
                        if fallback_text and not fallback_text.startswith("Error") and fallback_text.strip():
                            return fallback_text
                    except:
                        pass
                
                return "Transcription returned empty result. The audio might be too quiet, too short, or contain no speech. Please try recording again with clearer audio."
        else:
            # Use Whisper STT
            try:
                text = st.session_state.stt.transcribe_bytes(audio_bytes)
                if text and not text.startswith("Error") and text.strip():
                    return text
                elif text and text.startswith("Error"):
                    # Return the error message from Whisper
                    return text
                else:
                    return "Transcription returned empty result. The audio might be too quiet, too short, or contain no speech. Please try recording again with clearer audio."
            except Exception as e:
                # Catch any unexpected errors and return a user-friendly message
                error_msg = str(e)
                if "file" in error_msg.lower() and ("not found" in error_msg.lower() or "cannot find" in error_msg.lower()):
                    return "Error: Could not process audio file. Please try recording again."
                return f"Error during transcription: {error_msg}"
    except Exception as e:
        # Final catch-all for any unexpected errors
        error_msg = str(e)
        if "file" in error_msg.lower() and ("not found" in error_msg.lower() or "cannot find" in error_msg.lower()):
            return "Error: Could not process audio file. Please try recording again or use text input."
        return f"Error during transcription: {error_msg}"


def synthesize_speech(text: str) -> Optional[bytes]:
    """Synthesize text to speech"""
    if not st.session_state.tts:
        return None
    
    try:
        return st.session_state.tts.synthesize_to_bytes(text)
    except Exception as e:
        st.warning(f"Text-to-speech failed: {e}")
        return None


# Main UI
def main():
    st.title("🎤 AI Interview Partner")
    st.markdown("### Practice your interview skills with AI-powered mock interviews")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # Role selection
        available_roles = [
            "Software Engineer",
            "Product Manager",
            "Retail Associate",
            "Sales Representative"
        ]
        
        selected_role = st.selectbox(
            "Select Interview Role",
            options=available_roles,
            disabled=st.session_state.interview_started
        )
        
        # Start/End interview buttons
        col1, col2 = st.columns(2)
        
        with col1:
            if not st.session_state.interview_started:
                if st.button("🚀 Start Interview", use_container_width=True):
                    if initialize_interview(selected_role):
                        st.rerun()
            else:
                if st.button("⏹️ End Interview", use_container_width=True):
                    end_interview()
                    st.rerun()
        
        with col2:
            if st.button("🔄 Reset Session", use_container_width=True):
                st.session_state.interview_started = False
                st.session_state.conversation_history = []
                st.session_state.evaluation = None
                st.session_state.interview_agent = None
                st.session_state.session_id = str(uuid.uuid4())
                st.rerun()
        
        st.divider()
        
        # Session info
        st.subheader("Session Info")
        st.text(f"Session ID: {st.session_state.session_id[:8]}...")
        if st.session_state.current_role:
            st.text(f"Role: {st.session_state.current_role}")
        if st.session_state.conversation_history:
            st.text(f"Messages: {len(st.session_state.conversation_history)}")
        
        # User type indicator
        if hasattr(st.session_state, 'last_user_type'):
            st.divider()
            st.subheader("Detected User Type")
            st.info(st.session_state.last_user_type.replace('_', ' ').title())
    
    # Main content area
    if not st.session_state.interview_started:
        # Welcome screen
        st.info("👈 Select a role and click 'Start Interview' to begin")
        
        # Show evaluation if available
        if st.session_state.evaluation:
            display_evaluation()
    
    else:
        # Interview interface
        st.subheader(f"Interview: {st.session_state.current_role}")
        
        # Conversation display
        st.markdown("### 💬 Conversation")
        
        # Display conversation history
        for i, msg in enumerate(st.session_state.conversation_history):
            if msg["role"] == "assistant":
                with st.chat_message("assistant"):
                    st.write(msg["content"])
                    
                    # TTS button (optional - don't show if TTS fails)
                    if st.session_state.tts:
                        try:
                            audio_bytes = synthesize_speech(msg["content"])
                            if audio_bytes:
                                st.audio(audio_bytes, format="audio/wav")
                        except Exception:
                            # Silently fail - TTS is optional
                            pass
            else:
                with st.chat_message("user"):
                    st.write(msg["content"])
        
        # Input area
        st.divider()
        st.markdown("### 📝 Your Response")
        
        # Voice Input
        stt_type = st.session_state.get("stt_type", "whisper")
        if stt_type == "deepgram":
            st.markdown("**🎤 Voice Input:** Powered by Deepgram API (FREE & Reliable)")
        elif stt_type == "assemblyai":
            st.markdown("**🎤 Voice Input:** Powered by AssemblyAI API (FREE & Reliable)")
        elif stt_type == "huggingface":
            st.markdown("**🎤 Voice Input:** Powered by Hugging Face API (FREE)")
        elif stt_type == "openai":
            st.markdown("**🎤 Voice Input:** Powered by OpenAI Whisper API (Paid)")
        elif stt_type == "whisper":
            st.markdown("**🎤 Voice Input:** Powered by Local Whisper (FREE)")
        else:
            st.markdown("**🎤 Voice Input:** Not available")
        
        # Audio recorder
        try:
            from audio_recorder_streamlit import audio_recorder
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                audio_bytes = audio_recorder(
                    text="🎤 Click to record your answer (speak clearly for 2+ seconds)",
                    recording_color="#e74c3c",
                    neutral_color="#34495e",
                    icon_name="microphone",
                    icon_size="2x",
                    pause_threshold=2.0
                )
            
            with col2:
                stt_type = st.session_state.get("stt_type", "whisper")
                if stt_type == "deepgram":
                    st.info("💡 **FREE** Deepgram API")
                elif stt_type == "assemblyai":
                    st.info("💡 **FREE** AssemblyAI")
                elif stt_type == "huggingface":
                    st.info("💡 **FREE** Hugging Face")
                elif stt_type == "openai":
                    st.info("💡 **OpenAI** (Paid)")
                elif stt_type == "whisper":
                    st.info("💡 **FREE** Local Whisper")
                else:
                    st.info("💡 Not available")
            
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav")
                
                stt_type = st.session_state.get("stt_type", "whisper")
                if stt_type == "deepgram":
                    button_text = "🎯 Transcribe with Deepgram"
                    spinner_text = "🔄 Transcribing with Deepgram API (FREE)..."
                elif stt_type == "assemblyai":
                    button_text = "🎯 Transcribe with AssemblyAI"
                    spinner_text = "🔄 Transcribing with AssemblyAI API (FREE)..."
                elif stt_type == "huggingface":
                    button_text = "🎯 Transcribe with Hugging Face"
                    spinner_text = "🔄 Transcribing with Hugging Face API (FREE)..."
                elif stt_type == "openai":
                    button_text = "🎯 Transcribe with OpenAI"
                    spinner_text = "🔄 Transcribing with OpenAI Whisper API..."
                elif stt_type == "whisper":
                    button_text = "🎯 Transcribe Audio"
                    spinner_text = "🔄 Transcribing with Local Whisper..."
                else:
                    button_text = "🎯 Transcribe Audio"
                    spinner_text = "🔄 Transcribing..."
                
                if st.button(button_text, type="primary", use_container_width=True):
                    with st.spinner(spinner_text):
                        try:
                            # Edge case: Validate audio before processing
                            if not audio_bytes or len(audio_bytes) < 1000:
                                st.error("❌ Audio recording is too short")
                                st.info("💡 Please record at least 2-3 seconds of clear speech")
                                st.stop()
                            
                            transcribed_text = transcribe_audio(audio_bytes)
                            
                            # Edge case: Empty or None result
                            if not transcribed_text:
                                st.error("❌ Transcription returned empty result")
                                st.info("💡 **Tips for better transcription:**")
                                st.info("• Record at least 2-3 seconds of clear speech")
                                st.info("• Speak clearly and avoid background noise")
                                st.info("• Make sure your microphone is working")
                                st.info("• Use text input below as an alternative")
                                st.stop()
                            elif transcribed_text.startswith("Error") or transcribed_text.startswith("Model is loading") or "410" in transcribed_text or "no longer available" in transcribed_text.lower() or "file" in transcribed_text.lower() or "quota" in transcribed_text.lower() or "billing" in transcribed_text.lower():
                                # Check for quota/billing errors - switch to free options
                                if "quota" in transcribed_text.lower() or "billing" in transcribed_text.lower() or "insufficient_quota" in transcribed_text.lower() or "429" in transcribed_text:
                                    st.error("❌ **OpenAI Quota Exceeded**")
                                    st.warning("Switching to FREE options (Local Whisper or Hugging Face API)")
                                    st.info("💡 The app will now use free transcription. Please try recording again!")
                                    # Force refresh to use free options
                                    st.rerun()
                                # Check for file-related errors
                                elif "file" in transcribed_text.lower() and ("not found" in transcribed_text.lower() or "cannot find" in transcribed_text.lower() or "could not" in transcribed_text.lower()):
                                    st.error("❌ **Audio Processing Error**")
                                    st.warning("The audio file could not be processed. This is usually a temporary issue.")
                                    st.info("💡 **Please try:**")
                                    st.info("• Record your audio again (make sure to speak for 2+ seconds)")
                                    st.info("• Wait a moment and try again")
                                    st.info("• Use text input below as an alternative")
                                elif "Model is loading" in transcribed_text:
                                    st.warning(f"⚠️ {transcribed_text}")
                                    st.info("💡 Hugging Face model is starting up. Wait 10-20 seconds and try again!")
                                elif "410" in transcribed_text or "no longer available" in transcribed_text.lower():
                                    st.error("🔴 **API Endpoint Issue Detected**")
                                    st.info("💡 The Hugging Face API endpoint may have changed. The app is trying alternative endpoints. If this persists, please use text input below or check your internet connection.")
                                else:
                                    st.warning(f"⚠️ {transcribed_text}")
                                    st.info("💡 Try recording again or use text input below")
                            elif transcribed_text.strip():
                                # Success - process the transcription
                                st.success(f"✅ **Transcribed:** {transcribed_text}")
                                try:
                                    process_user_response(transcribed_text.strip())
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"❌ Error processing response: {str(e)}")
                                    st.info("💡 Please try again or use text input below")
                            else:
                                # Edge case: Only whitespace
                                st.error("❌ Transcription returned empty result")
                                st.info("💡 The audio might be too quiet or contain no speech")
                                st.info("💡 Try recording again with clearer audio or use text input below")
                        except KeyboardInterrupt:
                            st.warning("⚠️ Transcription was interrupted")
                            st.info("💡 Please try again")
                        except MemoryError:
                            st.error("❌ Not enough memory to process audio")
                            st.info("💡 Please try a shorter recording or use text input")
                        except Exception as e:
                            # Comprehensive error handling
                            error_msg = str(e)
                            st.error(f"❌ Error: {error_msg[:200]}")  # Limit error message length
                            st.info("💡 **Troubleshooting:**")
                            st.info("• Make sure you recorded at least 2-3 seconds of clear speech")
                            st.info("• Check that your microphone is working")
                            st.info("• Try using text input below as an alternative")
        except ImportError:
            # Fallback: File upload
            st.info("🎤 **Voice Input:** Upload an audio file or use text input below")
            uploaded_audio = st.file_uploader(
                "📁 Upload audio file (WAV, MP3, M4A)", 
                type=['wav', 'mp3', 'm4a', 'ogg'],
                help="Record on your phone/computer, then upload."
            )
            
            if uploaded_audio:
                st.audio(uploaded_audio, format="audio/wav")
                button_text = "🎯 Transcribe Audio" if st.session_state.get("stt_type") == "whisper" else "🎯 Transcribe with Hugging Face"
                if st.button(button_text, type="primary"):
                    stt_type = st.session_state.get("stt_type", "whisper")
                    spinner_text = "🔄 Transcribing with Whisper..." if stt_type == "whisper" else "🔄 Transcribing with Hugging Face..."
                    with st.spinner(spinner_text):
                        try:
                            audio_bytes = uploaded_audio.read()
                            transcribed_text = transcribe_audio(audio_bytes)
                            
                            if transcribed_text and transcribed_text.strip() and not transcribed_text.startswith("Error"):
                                st.success(f"✅ **Transcribed:** {transcribed_text}")
                                process_user_response(transcribed_text)
                                st.rerun()
                            else:
                                st.error(f"❌ Transcription failed: {transcribed_text}")
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
        
        st.divider()
        
        # Single Text Input (Alternative to voice)
        st.markdown("**💬 Or Type Your Answer:**")
        user_input = st.chat_input("Type your answer here and press Enter...")
        
        if user_input:
            if user_input.strip():  # Only process non-empty input
                process_user_response(user_input.strip())
                st.rerun()


def display_evaluation():
    """Display interview evaluation"""
    st.header("📊 Interview Feedback")
    
    evaluation = st.session_state.evaluation
    if not evaluation:
        return
    
    # Overall score
    overall_score = evaluation.get("overall_score", 0)
    
    # Color coding
    if overall_score >= 80:
        score_color = "🟢"
    elif overall_score >= 60:
        score_color = "🟡"
    else:
        score_color = "🔴"
    
    st.metric("Overall Score", f"{score_color} {overall_score:.1f}/100")
    
    # Detailed scores
    st.subheader("Detailed Scores")
    scores = evaluation.get("scores", {})
    
    cols = st.columns(5)
    score_items = list(scores.items())
    for i, (category, score) in enumerate(score_items):
        with cols[i]:
            st.metric(
                category.replace("_", " ").title(),
                f"{score:.1f}/100"
            )
    
    # STAR Analysis
    if evaluation.get("star_analysis"):
        st.subheader("STAR Framework Analysis")
        star_analysis = evaluation["star_analysis"]
        
        if star_analysis.get("detected"):
            st.success("✓ STAR framework detected in your responses")
        else:
            st.warning("✗ STAR framework not effectively used")
        
        if star_analysis.get("recommendation"):
            st.info(star_analysis["recommendation"])
    
    # Speech Analysis
    if evaluation.get("speech_analysis"):
        st.subheader("Speech Pattern Analysis")
        speech = evaluation["speech_analysis"]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Filler Ratio", f"{speech.get('filler_ratio', 0):.1%}")
        with col2:
            st.metric("Hesitation", f"{speech.get('hesitation_score', 0):.2f}")
        with col3:
            st.metric("Monotony", f"{speech.get('monotony_score', 0):.2f}")
        
        if speech.get("recommendations"):
            for rec in speech["recommendations"]:
                st.text(f"• {rec}")
    
    # Strengths and Weaknesses
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("✅ Strengths")
        strengths = evaluation.get("strengths", [])
        for strength in strengths:
            st.success(f"• {strength}")
    
    with col2:
        st.subheader("⚠️ Areas for Improvement")
        weaknesses = evaluation.get("weaknesses", [])
        for weakness in weaknesses:
            st.warning(f"• {weakness}")
    
    # Actionable Improvements
    st.subheader("💡 Actionable Improvements")
    improvements = evaluation.get("improvements", [])
    for i, improvement in enumerate(improvements, 1):
        st.text(f"{i}. {improvement}")
    
    # Sample Improved Response
    if evaluation.get("sample_improved_response"):
        st.subheader("📝 Sample Improved Response")
        with st.expander("View Example"):
            st.text(evaluation["sample_improved_response"])
    
    # Summary
    if evaluation.get("summary"):
        st.subheader("📋 Summary")
        st.info(evaluation["summary"])
    
    # Export PDF
    st.divider()
    st.subheader("📄 Export Feedback")
    
    if st.button("📥 Download PDF Report"):
        try:
            session_info = {
                "role": st.session_state.current_role or "Unknown",
                "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            
            pdf_path = st.session_state.pdf_exporter.export_feedback(
                evaluation,
                session_info
            )
            
            with open(pdf_path, "rb") as pdf_file:
                st.download_button(
                    label="Download PDF",
                    data=pdf_file.read(),
                    file_name=f"interview_feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
            
            # Clean up
            if os.path.exists(pdf_path):
                os.unlink(pdf_path)
        
        except Exception as e:
            st.error(f"Error generating PDF: {e}")


if __name__ == "__main__":
    main()

