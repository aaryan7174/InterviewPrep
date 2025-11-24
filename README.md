# AI Interview Partner

A sophisticated AI-powered mock interview application that conducts realistic role-based interviews with adaptive questioning, personality detection, and comprehensive feedback.

## 🎯 Features

### Core Capabilities
- **Role-Based Interviews**: Pre-configured templates for Software Engineer, Product Manager, Retail Associate, and Sales Representative
- **Adaptive Questioning**: Dynamic follow-up questions based on user responses
- **Personality Detection**: Automatically detects user type (confused, efficient, chatty, edge-case) and adapts accordingly
- **Voice Interaction**: Full speech-to-text (Whisper) and text-to-speech (ElevenLabs/Coqui) support
- **State Persistence**: Conversation history stored in ChromaDB for context retention
- **Comprehensive Evaluation**: Multi-axis scoring with actionable feedback

### Edge Case Handling
- User silence detection
- "I don't know" responses
- Off-topic responses
- One-word answers
- Oversharing/ranting
- Role switching mid-conversation
- User questions to the bot
- Role-reversal attempts
- Multi-language support with language detection
- Interruptions and corrections
- Emotional tone changes
- Aggressive/disrespectful behavior
- Nonsense input detection

### Evaluation System
- **5-Axis Scoring**: Clarity, Depth, Confidence, Structure, Domain Knowledge
- **STAR Framework Detection**: Identifies and evaluates Situation-Task-Action-Result responses
- **Speech Analysis**: Detects filler words, hesitation, and monotony
- **Structured Feedback**: Summary, scores, strengths, weaknesses, and actionable improvements
- **PDF Export**: Professional feedback reports

## 🏗️ Architecture

```
/ai-interview-partner
│
├─ app.py                          # Main Streamlit application
├─ agent/
│ ├─ interview_agent.py            # Core interview logic with LangChain
│ ├─ evaluator.py                 # Post-interview evaluation and scoring
│ ├─ personality_classifier.py    # User personality/type detection
│ └─ state_manager.py             # Conversation state management
│
├─ templates/
│ ├─ software_engineer.yaml        # Interview template for SWE role
│ ├─ product_manager.yaml         # Interview template for PM role
│ ├─ retail_associate.yaml        # Interview template for retail role
│ └─ sales_rep.yaml               # Interview template for sales role
│
├─ memory/
│ └─ chroma_store/                 # ChromaDB persistent storage
│
├─ utils/
│ ├─ stt.py                        # Speech-to-text (Whisper)
│ ├─ tts.py                        # Text-to-speech (ElevenLabs/Coqui)
│ ├─ audio_tools.py               # Audio processing utilities
│ └─ export_pdf.py                # PDF report generation
│
├─ .env.example                    # Environment variables template
├─ README.md                       # This file
└─ requirements.txt                # Python dependencies
```

## 🛠️ Tech Stack

- **Framework**: Streamlit
- **AI/LLM**: LangChain + Groq API
- **Vector Store**: ChromaDB
- **Speech-to-Text**: OpenAI Whisper
- **Text-to-Speech**: ElevenLabs / Coqui TTS
- **PDF Generation**: ReportLab / FPDF

## 📦 Setup Instructions

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd InterviewApp
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   # Copy the example file
   cp .env.example .env
   
   # Edit .env and add your API keys:
   # - GROQ_API_KEY (required)
   # - ELEVENLABS_API_KEY (optional, for TTS)
   # - OPENAI_API_KEY (optional, for Whisper cloud)
   ```

5. **Create necessary directories**
   ```bash
   mkdir -p memory/chroma_store
   ```

6. **Run the application**
   ```bash
   streamlit run app.py
   ```

The application will open in your default web browser at `http://localhost:8501`

## 🎮 Usage

### Starting an Interview

1. **Select a Role**: Choose from the dropdown (Software Engineer, Product Manager, etc.)
2. **Choose Input Method**: 
   - Voice: Click the microphone button and speak
   - Text: Type your response in the chat input
3. **Respond to Questions**: Answer naturally - the AI will adapt to your style
4. **End Interview**: Click "End Interview" when finished
5. **View Feedback**: Review your scores and feedback
6. **Export PDF**: Download a comprehensive feedback report

### Demo Scenarios

The system adapts to different user types:

- **Confused User**: Detects uncertainty and switches to guided coaching mode with simplified questions
- **Efficient User**: Recognizes concise answers and maintains a direct, professional tone
- **Chatty User**: Detects verbose responses and gently redirects to stay on topic
- **Edge Cases**: Handles silence, "I don't know" responses, off-topic answers, role-reversal attempts, and other edge cases gracefully


## 🔧 Configuration

### Customizing Interview Templates

Edit YAML files in `templates/` to customize:
- Role-specific questions
- Question categories
- Difficulty levels
- Follow-up question patterns

### Adjusting Personality Detection

Modify `agent/personality_classifier.py` to:
- Add new personality types
- Adjust detection thresholds
- Customize adaptation strategies

### API Configuration

- **Groq**: Fast inference for interview questions
- **ElevenLabs**: High-quality TTS (optional)
- **Coqui TTS**: Open-source alternative (optional)
- **Whisper**: Local or cloud STT

## 🚀 Future Enhancements

- [ ] Multi-language interview support
- [ ] Video analysis for body language
- [ ] Real-time emotion detection
- [ ] Custom role template builder UI
- [ ] Interview practice analytics dashboard
- [ ] Integration with job boards
- [ ] Collaborative interview sessions
- [ ] Advanced speech pattern analysis
- [ ] Industry-specific question banks
- [ ] AI-powered resume matching

## 📝 License

This project is open source and available for educational and commercial use.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📧 Support

For issues, questions, or feature requests, please open an issue on the repository.

---

Built with LangChain, Groq, and Streamlit


