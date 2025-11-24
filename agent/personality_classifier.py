"""
Personality Classifier
Detects user type and behavior patterns to adapt interview style
"""

from typing import Dict, List, Optional, Tuple
from enum import Enum
import re


class UserType(Enum):
    """User personality types"""
    CONFUSED = "confused"
    EFFICIENT = "efficient"
    CHATTY = "chatty"
    EDGE_CASE = "edge_case"
    NORMAL = "normal"


class PersonalityClassifier:
    """Classifies user personality and behavior patterns"""
    
    def __init__(self):
        """Initialize the classifier"""
        self.confusion_indicators = [
            "i don't know", "i'm not sure", "i guess", "maybe", "perhaps",
            "i think", "i'm confused", "what do you mean", "can you explain",
            "i don't understand", "not really", "kind of", "sort of"
        ]
        
        self.efficiency_indicators = [
            "direct", "concise", "brief", "straightforward", "to the point"
        ]
        
        self.chatty_indicators = [
            "long responses", "verbose", "rambling", "tangential"
        ]
        
        self.edge_case_indicators = [
            "silence", "one word", "off topic", "nonsense", "aggressive",
            "role reversal", "refusal", "interruption"
        ]
        
        self.filler_words = [
            "um", "uh", "like", "you know", "so", "well", "actually",
            "basically", "literally", "right", "okay"
        ]
    
    def classify_user(self, conversation_history: List[Dict[str, str]], 
                     current_response: str) -> Tuple[UserType, Dict[str, any]]:
        """
        Classify user type based on conversation history and current response
        
        Args:
            conversation_history: List of previous messages
            current_response: Current user response
            
        Returns:
            Tuple of (UserType, confidence_metrics)
        """
        if not current_response:
            return UserType.EDGE_CASE, {"reason": "silence", "confidence": 1.0}
        
        response_lower = current_response.lower().strip()
        
        # Check for edge cases first
        edge_case_type, edge_confidence = self._detect_edge_cases(response_lower, conversation_history)
        if edge_confidence > 0.7:
            return edge_case_type, {"reason": edge_case_type.value, "confidence": edge_confidence}
        
        # Analyze response characteristics
        metrics = self._analyze_response(current_response, conversation_history)
        
        # Classify based on metrics
        if metrics["confusion_score"] > 0.6:
            return UserType.CONFUSED, metrics
        elif metrics["efficiency_score"] > 0.7:
            return UserType.EFFICIENT, metrics
        elif metrics["chatty_score"] > 0.6:
            return UserType.CHATTY, metrics
        else:
            return UserType.NORMAL, metrics
    
    def _detect_edge_cases(self, response: str, history: List[Dict]) -> Tuple[UserType, float]:
        """
        Detect edge case behaviors with enhanced detection
        
        Returns:
            Tuple of (UserType, confidence)
        """
        response_lower = response.lower().strip()
        word_count = len(response.split())
        
        # Silence or very short responses
        if word_count <= 1:
            if word_count == 0:
                return UserType.EDGE_CASE, 1.0  # Complete silence
            # Single word responses
            single_word = response.split()[0].lower()
            if single_word in ["yes", "no", "ok", "sure", "maybe", "idk", "idk"]:
                return UserType.EDGE_CASE, 0.9
            return UserType.EDGE_CASE, 0.85
        
        # Explicit uncertainty indicators
        uncertainty_phrases = [
            "i don't know", "i don't know", "no idea", "not sure", 
            "i'm not sure", "unsure", "no clue", "beats me",
            "i have no idea", "i'm confused", "what do you mean"
        ]
        if any(phrase in response_lower for phrase in uncertainty_phrases):
            return UserType.EDGE_CASE, 0.85
        
        # Refusal to answer
        refusal_phrases = [
            "i won't", "i can't", "i refuse", "i don't want to",
            "skip", "pass", "next question", "i'd rather not"
        ]
        if any(phrase in response_lower for phrase in refusal_phrases):
            return UserType.EDGE_CASE, 0.9
        
        # Nonsense detection (random characters, emojis only, etc.)
        if self._is_nonsense(response):
            return UserType.EDGE_CASE, 0.95
        
        # Role reversal attempts
        role_reversal_phrases = [
            "ask me", "interview me", "what about you", "your turn",
            "how about you", "what's your", "tell me about yourself",
            "can you tell me", "i want to know about you"
        ]
        if any(phrase in response_lower for phrase in role_reversal_phrases):
            return UserType.EDGE_CASE, 0.85
        
        # Aggressive/disrespectful language
        if self._is_aggressive(response):
            return UserType.EDGE_CASE, 0.95
        
        # Off-topic detection (requires context from history)
        if len(history) > 2:
            if self._is_off_topic(response, history):
                return UserType.EDGE_CASE, 0.75
        
        # Invalid input detection (beyond bot's capabilities)
        invalid_phrases = [
            "play music", "open", "search for", "what's the weather",
            "set a reminder", "call", "send email", "make a reservation"
        ]
        if any(phrase in response_lower for phrase in invalid_phrases):
            return UserType.EDGE_CASE, 0.9
        
        # Repeated same response
        if len(history) >= 2:
            last_user_response = ""
            for msg in reversed(history):
                if msg.get("role") == "user":
                    last_user_response = msg.get("content", "").lower().strip()
                    break
            if last_user_response and response_lower == last_user_response:
                return UserType.EDGE_CASE, 0.8
        
        return UserType.NORMAL, 0.0
    
    def _analyze_response(self, response: str, history: List[Dict]) -> Dict[str, float]:
        """
        Analyze response characteristics
        
        Returns:
            Dictionary of metric scores
        """
        word_count = len(response.split())
        char_count = len(response)
        
        # Confusion score
        confusion_score = sum(
            1 for indicator in self.confusion_indicators 
            if indicator in response.lower()
        ) / max(len(self.confusion_indicators), 1)
        
        # Efficiency score (short, direct responses)
        efficiency_score = 0.0
        if word_count < 50 and word_count > 5:
            efficiency_score = 0.5
        if word_count < 30:
            efficiency_score = 0.8
        if any(ind in response.lower() for ind in self.efficiency_indicators):
            efficiency_score = min(efficiency_score + 0.3, 1.0)
        
        # Chatty score (long, verbose responses)
        chatty_score = 0.0
        if word_count > 200:
            chatty_score = 0.8
        elif word_count > 100:
            chatty_score = 0.5
        
        # Filler word count
        filler_count = sum(
            response.lower().count(filler) 
            for filler in self.filler_words
        )
        filler_ratio = filler_count / max(word_count, 1)
        
        # Hesitation detection
        hesitation_score = filler_ratio * 2  # Scale up
        
        return {
            "confusion_score": min(confusion_score, 1.0),
            "efficiency_score": min(efficiency_score, 1.0),
            "chatty_score": min(chatty_score, 1.0),
            "filler_ratio": filler_ratio,
            "hesitation_score": min(hesitation_score, 1.0),
            "word_count": word_count,
            "response_length": char_count
        }
    
    def _is_nonsense(self, text: str) -> bool:
        """Check if text is nonsense (random chars, emojis only, etc.)"""
        # Remove emojis and check if meaningful text remains
        text_clean = re.sub(r'[^\w\s]', '', text)
        if len(text_clean.strip()) < 3:
            return True
        
        # Check for repeated characters
        if re.search(r'(.)\1{4,}', text):
            return True
        
        # Check for random character sequences
        if len(set(text.lower().split())) < 2 and len(text.split()) > 3:
            return True
        
        return False
    
    def _is_aggressive(self, text: str) -> bool:
        """Detect aggressive or disrespectful language"""
        aggressive_patterns = [
            r'\b(stupid|idiot|dumb|shut up|shutup)\b',
            r'\b(f\*\*k|damn|hell)\b',
            r'!{3,}',  # Multiple exclamation marks
            r'[A-Z]{5,}',  # ALL CAPS
        ]
        
        text_lower = text.lower()
        for pattern in aggressive_patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        
        return False
    
    def _is_off_topic(self, response: str, history: List[Dict]) -> bool:
        """Detect if response is off-topic"""
        # Simple heuristic: check if response contains keywords from last question
        if len(history) < 2:
            return False
        
        # Get last assistant message (question)
        last_question = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_question = msg.get("content", "").lower()
                break
        
        if not last_question:
            return False
        
        # Extract key terms from question
        question_terms = set(re.findall(r'\b\w{4,}\b', last_question))
        response_terms = set(re.findall(r'\b\w{4,}\b', response.lower()))
        
        # If no overlap, likely off-topic
        if question_terms and not (question_terms & response_terms):
            return True
        
        return False
    
    def get_adaptation_strategy(self, user_type: UserType, metrics: Dict) -> Dict[str, str]:
        """
        Get adaptation strategy based on user type
        
        Returns:
            Dictionary with tone, style, and approach recommendations
        """
        strategies = {
            UserType.CONFUSED: {
                "tone": "supportive and encouraging",
                "style": "simplified, step-by-step",
                "approach": "guided coaching",
                "question_type": "clarifying and structured",
                "feedback_style": "constructive with examples"
            },
            UserType.EFFICIENT: {
                "tone": "professional and direct",
                "style": "concise and focused",
                "approach": "deep technical/professional",
                "question_type": "challenging and specific",
                "feedback_style": "brief and actionable"
            },
            UserType.CHATTY: {
                "tone": "friendly but redirecting",
                "style": "focused and structured",
                "approach": "gentle redirection",
                "question_type": "specific and time-bound",
                "feedback_style": "summarized key points"
            },
            UserType.EDGE_CASE: {
                "tone": "professional and patient",
                "style": "clear and direct",
                "approach": "edge case handling",
                "question_type": "alternative or simplified",
                "feedback_style": "supportive and encouraging"
            },
            UserType.NORMAL: {
                "tone": "professional and friendly",
                "style": "balanced",
                "approach": "standard interview",
                "question_type": "standard follow-ups",
                "feedback_style": "comprehensive"
            }
        }
        
        return strategies.get(user_type, strategies[UserType.NORMAL])


