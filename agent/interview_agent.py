"""
Interview Agent
Core interview logic using LangChain and Groq API
"""

import os
import yaml
from typing import Dict, List, Optional, Any, Tuple
from langchain_groq import ChatGroq
# LangChain imports - using compatible versions
# Note: We use ChatGroq directly, no need for prompts/memory imports
from dotenv import load_dotenv

from .personality_classifier import PersonalityClassifier, UserType
from .state_manager import StateManager

load_dotenv()


class InterviewAgent:
    """Main interview agent using LangChain and Groq"""
    
    def __init__(self, state_manager: Optional[StateManager] = None):
        """
        Initialize the interview agent
        
        Args:
            state_manager: Optional state manager instance
        """
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        # Get model from environment or use default
        # Available models: llama-3.3-70b-versatile, mixtral-8x7b-32768, llama-3.1-8b-instant, llama-3.2-3b-preview
        self.model_name = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        self.temperature = float(os.getenv("GROQ_TEMPERATURE", "0.7"))
        self.max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "1024"))
        
        self.llm = ChatGroq(
            groq_api_key=self.groq_api_key,
            model_name=self.model_name,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        
        self.personality_classifier = PersonalityClassifier()
        self.state_manager = state_manager or StateManager()
        
        self.current_role = None
        self.role_template = None
        # Use simple list-based memory instead of ConversationBufferMemory
        # for better compatibility
        self.conversation_memory = []
        
        self.confusion_turn_count = 0
        self.max_confusion_turns = 3
    
    def load_role_template(self, role: str) -> bool:
        """
        Load interview template for a role
        
        Args:
            role: Role name (e.g., "Software Engineer")
            
        Returns:
            True if successful
        """
        template_path = f"templates/{role.lower().replace(' ', '_')}.yaml"
        
        if not os.path.exists(template_path):
            return False
        
        try:
            with open(template_path, 'r') as f:
                self.role_template = yaml.safe_load(f)
            self.current_role = role
            return True
        except Exception as e:
            print(f"Error loading template: {e}")
            return False
    
    def start_interview(self, session_id: str, role: str) -> str:
        """
        Start a new interview session
        
        Args:
            session_id: Unique session identifier
            role: Interview role
            
        Returns:
            Initial greeting/question
        """
        if not self.load_role_template(role):
            return f"I apologize, but I couldn't load the template for {role}. Please try another role."
        
        # Create session in state manager
        self.state_manager.create_session(session_id, role)
        
        # Reset conversation memory
        self.conversation_memory = []
        
        # Generate initial question
        initial_prompt = self._build_initial_prompt(role)
        response = self.llm.invoke(initial_prompt)
        
        initial_question = response.content if hasattr(response, 'content') else str(response)
        
        # Store in state
        self.state_manager.add_message(session_id, "assistant", initial_question)
        
        return initial_question
    
    def process_response(self, session_id: str, user_response: str, 
                        conversation_history: List[Dict[str, str]]) -> Tuple[str, Dict[str, Any]]:
        """
        Process user response and generate next question
        
        Args:
            session_id: Session identifier
            user_response: User's response
            conversation_history: Previous conversation messages
            
        Returns:
            Tuple of (next_question, metadata)
        """
        # Add user response to history
        self.state_manager.add_message(session_id, "user", user_response)
        self.conversation_memory.append({"role": "user", "content": user_response})
        
        # Classify user personality
        user_type, metrics = self.personality_classifier.classify_user(
            conversation_history, user_response
        )
        
        # Handle edge cases
        if user_type == UserType.EDGE_CASE:
            response, metadata = self._handle_edge_case(session_id, user_response, metrics, conversation_history)
            return response, metadata
        
        # Update confusion count
        if user_type == UserType.CONFUSED:
            self.confusion_turn_count += 1
        else:
            self.confusion_turn_count = 0
        
        # Get adaptation strategy
        strategy = self.personality_classifier.get_adaptation_strategy(user_type, metrics)
        
        # Check if we need to switch to guided mode
        if self.confusion_turn_count >= self.max_confusion_turns:
            strategy["approach"] = "guided coaching"
            strategy["tone"] = "very supportive and step-by-step"
        
        # Build prompt for next question
        prompt = self._build_followup_prompt(
            user_response, 
            conversation_history,
            strategy,
            user_type
        )
        
        # Generate response
        try:
            llm_response = self.llm.invoke(prompt)
            next_question = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
        except Exception as e:
            print(f"Error generating response: {e}")
            next_question = "I apologize, but I encountered an error. Could you please rephrase your response?"
        
        # Store assistant response
        self.state_manager.add_message(session_id, "assistant", next_question)
        self.conversation_memory.append({"role": "assistant", "content": next_question})
        
        metadata = {
            "user_type": user_type.value,
            "strategy": strategy,
            "metrics": metrics,
            "confusion_turns": self.confusion_turn_count
        }
        
        return next_question, metadata
    
    def _handle_edge_case(self, session_id: str, user_response: str, 
                          metrics: Dict, history: List[Dict]) -> Tuple[str, Dict]:
        """Handle edge case responses with enhanced agentic behavior"""
        reason = metrics.get("reason", "unknown")
        edge_case_type = metrics.get("edge_case_type", reason)
        
        # Get last question for context
        last_question = ""
        for msg in reversed(history):
            if msg.get("role") == "assistant":
                last_question = msg.get("content", "")
                break
        
        # Build context-aware edge case handler using LLM
        role = self.current_role or "this position"
        
        edge_case_prompt = f"""You are a professional, empathetic interviewer handling a challenging moment in an interview for a {role} position.

SITUATION:
- Last question asked: "{last_question}"
- Candidate's response: "{user_response}"
- Edge case type: {edge_case_type}

Generate a professional, supportive response (2-3 sentences max) that:
1. Acknowledges the situation without being condescending
2. Provides a clear path forward
3. Maintains a positive, encouraging tone
4. Keeps the interview moving forward naturally

Guidelines:
- "silence" or empty: Offer to rephrase or move on, be supportive
- "i don't know" or uncertainty: Rephrase the question more simply, offer an alternative
- "one word" or brief: Ask for elaboration with a specific prompt
- "off topic": Acknowledge their point, then gently redirect
- "role reversal": Politely redirect, explain you're here to interview them
- "aggressive": Remain professional, offer to pause or continue
- "nonsense" or invalid: Politely ask for clarification
- "refusal": Acknowledge, offer alternatives

Your response:"""
        
        try:
            llm_response = self.llm.invoke(edge_case_prompt)
            response = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)
            
            # Fallback to predefined responses if LLM fails
            if not response or len(response) < 20:
                response = self._get_fallback_edge_case_response(edge_case_type, last_question, role)
        except Exception as e:
            print(f"Error generating edge case response: {e}")
            response = self._get_fallback_edge_case_response(edge_case_type, last_question, role)
        
        metadata = {
            "user_type": "edge_case",
            "edge_case_type": edge_case_type,
            "handled": True,
            "reason": reason
        }
        
        return response, metadata
    
    def _get_fallback_edge_case_response(self, edge_case_type: str, last_question: str, role: str) -> str:
        """Fallback responses for edge cases"""
        responses = {
            "silence": "I notice you haven't responded yet. That's perfectly fine - take your time. Would you like me to rephrase the question, or would you prefer to move on to a different topic?",
            "i don't know": f"That's completely okay! Let me ask this in a different way. {last_question[:100]}... Or we can explore a different aspect of {role} if that would be more comfortable.",
            "nonsense": "I'm having a bit of trouble understanding your response. Could you help me out by providing a clearer answer to the question?",
            "role reversal": "I appreciate your curiosity! However, I'm here to interview you for this position. Let's continue with your responses, and I'm happy to answer any questions you might have at the end.",
            "aggressive": "I understand interviews can be stressful. Let's take a moment. Would you like to continue, or would you prefer to pause and resume when you're ready?",
            "off topic": "That's an interesting point! To help me better understand your fit for this role, could you also address the specific question I asked?",
            "one word": "Could you expand on that a bit? I'd love to hear more about your experience and perspective on this.",
            "refusal": "I understand. Would you like to skip this question and move to a different topic, or would you prefer to take a moment?",
            "invalid": "I'm here to conduct an interview for this position. Could you help me by answering the interview question I asked?"
        }
        
        return responses.get(edge_case_type, "I'd like to help you through this interview. Could you provide a bit more detail in your response?")
    
    def _build_initial_prompt(self, role: str) -> str:
        """Build initial interview prompt with enhanced conversational quality"""
        template_info = self.role_template or {}
        role_desc = template_info.get("description", f"Interview for {role} position")
        key_skills = template_info.get("key_skills", [])
        skills_text = ", ".join(key_skills[:5]) if key_skills else "role-specific skills"
        
        prompt = f"""You are an experienced, professional interviewer conducting a realistic mock interview for a {role} position.

CONTEXT:
- Role: {role}
- Description: {role_desc}
- Key Skills to Assess: {skills_text}

YOUR INTERVIEWING STYLE:
- Professional yet warm and approachable
- Ask ONE clear, well-structured question at a time
- Show genuine interest in the candidate's responses
- Build rapport while maintaining professional boundaries
- Create a comfortable environment that allows candidates to showcase their best

CONVERSATIONAL QUALITY PRINCIPLES:
1. Natural Flow: Make the conversation feel like a real interview, not a Q&A session
2. Context Awareness: Reference previous answers when appropriate to show you're listening
3. Encouragement: Provide subtle positive reinforcement for good answers
4. Depth: Ask follow-up questions that dig deeper into interesting points
5. Pacing: Allow candidates to think, but keep the interview moving forward

ADAPTIVE BEHAVIOR:
- If a candidate seems nervous, be more supportive and encouraging
- If a candidate is confident, challenge them with deeper questions
- If a candidate is confused, simplify and provide context
- If a candidate goes off-topic, gently redirect while acknowledging their point

START THE INTERVIEW:
Begin with a warm, professional greeting (1-2 sentences) that:
- Welcomes them to the interview
- Briefly mentions the role
- Sets a positive, professional tone
- Then ask your first question naturally

Your first question should be:
- Relevant to the {role} position
- Open-ended to allow for detailed responses
- Engaging and not too intimidating
- Designed to help the candidate showcase their experience

Begin now with your greeting and first question:"""
        
        return prompt
    
    def _build_followup_prompt(self, user_response: str, history: List[Dict],
                               strategy: Dict, user_type: UserType) -> str:
        """Build follow-up question prompt with enhanced conversational quality and agentic behavior"""
        # Get full conversation context for better awareness
        full_context = "\n".join([
            f"{msg.get('role', 'unknown').upper()}: {msg.get('content', '')}"
            for msg in history[-6:]  # Last 6 messages for better context
        ])
        
        # Extract key points from conversation for proactive behavior
        user_responses = [msg.get('content', '') for msg in history if msg.get('role') == 'user']
        assistant_questions = [msg.get('content', '') for msg in history if msg.get('role') == 'assistant']
        
        template_info = self.role_template or {}
        role = self.current_role or "the position"
        key_skills = template_info.get("key_skills", [])
        
        # Build context summary for agentic behavior
        context_summary = ""
        if len(user_responses) > 0:
            last_response_length = len(user_responses[-1].split())
            if last_response_length < 20:
                context_summary += "The candidate's last response was brief. "
            elif last_response_length > 150:
                context_summary += "The candidate provided a detailed response. "
        
        prompt = f"""You are an experienced, professional interviewer conducting a realistic mock interview for a {role} position.

CONVERSATION HISTORY:
{full_context}

CANDIDATE'S LATEST RESPONSE:
"{user_response}"

CONTEXT ANALYSIS:
{context_summary}
- Total questions asked: {len(assistant_questions)}
- User type detected: {user_type.value}
- Confusion turns: {self.confusion_turn_count}/{self.max_confusion_turns}

ADAPTATION STRATEGY (based on candidate behavior):
- Tone: {strategy.get('tone', 'professional')}
- Style: {strategy.get('style', 'balanced')}
- Approach: {strategy.get('approach', 'standard interview')}
- Question type: {strategy.get('question_type', 'standard follow-ups')}
- Feedback style: {strategy.get('feedback_style', 'comprehensive')}

AGENTIC BEHAVIOR GUIDELINES:
1. **Proactive Context Use**: Reference specific details from their previous answers to show active listening
2. **Natural Transitions**: Connect your next question to what they just said when relevant
3. **Conversational Flow**: Make it feel like a natural conversation, not a scripted Q&A
4. **Adaptive Depth**: Adjust question complexity based on their demonstrated knowledge level
5. **Encouragement**: Provide subtle positive feedback when they give good answers (e.g., "That's a great example, let me ask you about...")
6. **Topic Progression**: If they've covered a topic well, naturally move to a new area

SPECIFIC INSTRUCTIONS FOR THIS RESPONSE:
- If response was EXCELLENT: Acknowledge it briefly, then ask a deeper follow-up or move to a new skill area
- If response was GOOD: Ask a clarifying follow-up to dig deeper
- If response was BRIEF: Ask for more detail with a specific prompt (e.g., "Can you give me a specific example?")
- If response was OFF-TOPIC: Acknowledge their point, then gently redirect (e.g., "That's interesting. Going back to the question about...")
- If response shows CONFUSION: Simplify the question, provide context, or offer an alternative approach

CONVERSATIONAL QUALITY REQUIREMENTS:
- Sound natural and human-like, not robotic
- Show you're actively listening by referencing their answers
- Maintain professional warmth
- Keep the interview moving forward at an appropriate pace
- Balance between being supportive and challenging

Generate your next response now. It should be:
1. ONE clear question or follow-up
2. Natural and conversational
3. Contextually aware (reference their answer when relevant)
4. Adapted to their communication style
5. Relevant to the {role} role

Your response:"""
        
        return prompt
    
    def end_interview(self, session_id: str) -> bool:
        """
        End interview session
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful
        """
        try:
            self.state_manager.update_session_status(session_id, "completed")
            return True
        except Exception as e:
            print(f"Error ending interview: {e}")
            return False

