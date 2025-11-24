"""
Interview Evaluator
Provides comprehensive scoring and feedback after interview completion
"""

from typing import Dict, List, Optional, Any
import re
from datetime import datetime


class InterviewEvaluator:
    """Evaluates interview performance and generates feedback"""
    
    def __init__(self):
        """Initialize the evaluator"""
        self.filler_words = [
            "um", "uh", "like", "you know", "so", "well", "actually",
            "basically", "literally", "right", "okay", "er", "ah"
        ]
        
        self.star_keywords = {
            "situation": ["situation", "context", "background", "when", "where"],
            "task": ["task", "goal", "objective", "challenge", "problem"],
            "action": ["action", "did", "implemented", "created", "developed", "worked"],
            "result": ["result", "outcome", "impact", "achieved", "improved", "solved"]
        }
    
    def evaluate_interview(self, conversation_history: List[Dict[str, str]], 
                          role: str) -> Dict[str, Any]:
        """
        Evaluate complete interview session
        
        Args:
            conversation_history: Full conversation history
            role: Interview role
            
        Returns:
            Comprehensive evaluation dictionary
        """
        user_responses = [
            msg["content"] for msg in conversation_history 
            if msg.get("role") == "user"
        ]
        
        if not user_responses:
            return self._empty_evaluation()
        
        # Calculate scores across 5 axes
        scores = {
            "clarity": self._score_clarity(user_responses),
            "depth": self._score_depth(user_responses),
            "confidence": self._score_confidence(user_responses),
            "structure": self._score_structure(user_responses),
            "domain_knowledge": self._score_domain_knowledge(user_responses, role)
        }
        
        # Overall score
        overall_score = sum(scores.values()) / len(scores)
        
        # Detect STAR framework usage
        star_analysis = self._analyze_star_framework(user_responses)
        
        # Speech pattern analysis
        speech_analysis = self._analyze_speech_patterns(user_responses)
        
        # Generate feedback
        feedback = self._generate_feedback(scores, star_analysis, speech_analysis, user_responses)
        
        return {
            "overall_score": round(overall_score * 100, 1),
            "scores": {k: round(v * 100, 1) for k, v in scores.items()},
            "star_analysis": star_analysis,
            "speech_analysis": speech_analysis,
            "strengths": feedback["strengths"],
            "weaknesses": feedback["weaknesses"],
            "improvements": feedback["improvements"],
            "sample_improved_response": feedback["sample_improved_response"],
            "summary": feedback["summary"],
            "timestamp": datetime.now().isoformat()
        }
    
    def _score_clarity(self, responses: List[str]) -> float:
        """Score clarity of responses (0-1)"""
        if not responses:
            return 0.0
        
        clarity_scores = []
        for response in responses:
            # Factors: sentence length, vocabulary diversity, coherence
            sentences = re.split(r'[.!?]+', response)
            avg_sentence_length = sum(len(s.split()) for s in sentences) / max(len(sentences), 1)
            
            # Ideal sentence length: 10-20 words
            if 10 <= avg_sentence_length <= 20:
                clarity_scores.append(0.8)
            elif 5 <= avg_sentence_length <= 30:
                clarity_scores.append(0.6)
            else:
                clarity_scores.append(0.4)
            
            # Check for clear structure
            if any(marker in response.lower() for marker in ["first", "second", "then", "finally", "because", "therefore"]):
                clarity_scores[-1] = min(clarity_scores[-1] + 0.2, 1.0)
        
        return sum(clarity_scores) / len(clarity_scores) if clarity_scores else 0.0
    
    def _score_depth(self, responses: List[str]) -> float:
        """Score depth of responses (0-1)"""
        if not responses:
            return 0.0
        
        depth_scores = []
        for response in responses:
            word_count = len(response.split())
            
            # Longer responses generally indicate more depth
            if word_count > 100:
                depth_scores.append(0.8)
            elif word_count > 50:
                depth_scores.append(0.6)
            elif word_count > 20:
                depth_scores.append(0.4)
            else:
                depth_scores.append(0.2)
            
            # Check for specific details, examples, numbers
            has_numbers = bool(re.search(r'\d+', response))
            has_examples = any(word in response.lower() for word in ["example", "instance", "case", "time"])
            has_specifics = any(word in response.lower() for word in ["specifically", "exactly", "precisely", "detail"])
            
            if has_numbers or has_examples or has_specifics:
                depth_scores[-1] = min(depth_scores[-1] + 0.2, 1.0)
        
        return sum(depth_scores) / len(depth_scores) if depth_scores else 0.0
    
    def _score_confidence(self, responses: List[str]) -> float:
        """Score confidence level (0-1)"""
        if not responses:
            return 0.0
        
        confidence_scores = []
        for response in responses:
            confidence = 0.7  # Base confidence
            
            # Reduce for hesitation indicators
            hesitation_phrases = ["i think", "i guess", "maybe", "perhaps", "not sure", "kind of"]
            hesitation_count = sum(1 for phrase in hesitation_phrases if phrase in response.lower())
            confidence -= hesitation_count * 0.1
            
            # Increase for definitive language
            definitive_phrases = ["i did", "i accomplished", "i achieved", "i solved", "i created"]
            definitive_count = sum(1 for phrase in definitive_phrases if phrase in response.lower())
            confidence += definitive_count * 0.1
            
            # Check filler words
            filler_count = sum(response.lower().count(filler) for filler in self.filler_words)
            confidence -= min(filler_count * 0.05, 0.3)
            
            confidence_scores.append(max(0.0, min(1.0, confidence)))
        
        return sum(confidence_scores) / len(confidence_scores) if confidence_scores else 0.0
    
    def _score_structure(self, responses: List[str]) -> float:
        """Score response structure (0-1)"""
        if not responses:
            return 0.0
        
        structure_scores = []
        for response in responses:
            structure = 0.5  # Base score
            
            # Check for organizational markers
            org_markers = ["first", "second", "third", "then", "next", "finally", "in conclusion"]
            marker_count = sum(1 for marker in org_markers if marker in response.lower())
            structure += min(marker_count * 0.1, 0.3)
            
            # Check for logical connectors
            connectors = ["because", "therefore", "however", "although", "as a result"]
            connector_count = sum(1 for conn in connectors if conn in response.lower())
            structure += min(connector_count * 0.1, 0.2)
            
            structure_scores.append(max(0.0, min(1.0, structure)))
        
        return sum(structure_scores) / len(structure_scores) if structure_scores else 0.0
    
    def _score_domain_knowledge(self, responses: List[str], role: str) -> float:
        """Score domain knowledge (0-1)"""
        if not responses:
            return 0.0
        
        # Role-specific keywords (simplified - in production, use more sophisticated NLP)
        role_keywords = {
            "software engineer": ["code", "algorithm", "function", "api", "database", "framework", "debug", "test"],
            "product manager": ["product", "user", "feature", "roadmap", "stakeholder", "metric", "strategy"],
            "retail associate": ["customer", "sales", "product", "inventory", "service", "store"],
            "sales rep": ["client", "prospect", "deal", "pipeline", "quota", "relationship", "close"]
        }
        
        keywords = role_keywords.get(role.lower(), [])
        if not keywords:
            return 0.5  # Neutral if role not recognized
        
        knowledge_scores = []
        for response in responses:
            keyword_count = sum(1 for keyword in keywords if keyword in response.lower())
            # Normalize by response length
            normalized_score = min(keyword_count / max(len(keywords) * 0.3, 1), 1.0)
            knowledge_scores.append(normalized_score)
        
        return sum(knowledge_scores) / len(knowledge_scores) if knowledge_scores else 0.0
    
    def _analyze_star_framework(self, responses: List[str]) -> Dict[str, Any]:
        """Analyze STAR framework usage"""
        star_scores = {"situation": 0, "task": 0, "action": 0, "result": 0}
        total_responses = len(responses)
        
        if total_responses == 0:
            return {"detected": False, "scores": star_scores, "recommendation": "Use STAR framework for behavioral questions"}
        
        for response in responses:
            response_lower = response.lower()
            for component, keywords in self.star_keywords.items():
                if any(keyword in response_lower for keyword in keywords):
                    star_scores[component] += 1
        
        # Normalize scores
        star_scores = {k: v / total_responses for k, v in star_scores.items()}
        
        # Determine if STAR was used
        detected = sum(star_scores.values()) >= 2.0  # At least 2 components mentioned
        
        recommendation = ""
        if not detected:
            recommendation = "Consider using the STAR framework (Situation, Task, Action, Result) for behavioral questions"
        elif star_scores["result"] < 0.5:
            recommendation = "Focus more on results and outcomes in your responses"
        elif star_scores["action"] < 0.5:
            recommendation = "Elaborate more on the specific actions you took"
        
        return {
            "detected": detected,
            "scores": star_scores,
            "recommendation": recommendation
        }
    
    def _analyze_speech_patterns(self, responses: List[str]) -> Dict[str, Any]:
        """Analyze speech patterns"""
        total_words = sum(len(r.split()) for r in responses)
        total_fillers = sum(r.lower().count(filler) for r in responses for filler in self.filler_words)
        
        filler_ratio = total_fillers / max(total_words, 1)
        
        # Detect monotony (repetitive phrases)
        all_text = " ".join(responses).lower()
        words = re.findall(r'\b\w+\b', all_text)
        if words:
            unique_ratio = len(set(words)) / len(words)
            monotony_score = 1.0 - unique_ratio
        else:
            monotony_score = 0.0
        
        # Hesitation detection
        hesitation_phrases = ["um", "uh", "er", "ah", "like", "you know"]
        hesitation_count = sum(all_text.count(phrase) for phrase in hesitation_phrases)
        hesitation_score = min(hesitation_count / max(total_words, 1) * 10, 1.0)
        
        return {
            "filler_ratio": round(filler_ratio, 3),
            "monotony_score": round(monotony_score, 2),
            "hesitation_score": round(hesitation_score, 2),
            "recommendations": self._get_speech_recommendations(filler_ratio, monotony_score, hesitation_score)
        }
    
    def _get_speech_recommendations(self, filler_ratio: float, monotony: float, hesitation: float) -> List[str]:
        """Get recommendations based on speech patterns"""
        recommendations = []
        
        if filler_ratio > 0.05:
            recommendations.append("Reduce filler words (um, uh, like) - practice pausing instead")
        
        if monotony > 0.5:
            recommendations.append("Vary your vocabulary and sentence structure to avoid repetition")
        
        if hesitation > 0.3:
            recommendations.append("Work on reducing hesitation - practice speaking more confidently")
        
        if not recommendations:
            recommendations.append("Your speech patterns are clear and professional")
        
        return recommendations
    
    def _generate_feedback(self, scores: Dict[str, float], star_analysis: Dict, 
                          speech_analysis: Dict, responses: List[str]) -> Dict[str, Any]:
        """Generate comprehensive feedback"""
        strengths = []
        weaknesses = []
        improvements = []
        
        # Analyze strengths
        if scores["clarity"] > 0.7:
            strengths.append("Clear and articulate communication")
        if scores["depth"] > 0.7:
            strengths.append("Detailed and thorough responses")
        if scores["confidence"] > 0.7:
            strengths.append("Confident delivery")
        if scores["structure"] > 0.7:
            strengths.append("Well-structured answers")
        if star_analysis["detected"]:
            strengths.append("Effective use of STAR framework")
        
        # Analyze weaknesses
        if scores["clarity"] < 0.5:
            weaknesses.append("Responses could be more clear and concise")
        if scores["depth"] < 0.5:
            weaknesses.append("Answers lack sufficient detail and examples")
        if scores["confidence"] < 0.5:
            weaknesses.append("Delivery shows hesitation and uncertainty")
        if scores["structure"] < 0.5:
            weaknesses.append("Responses lack clear organization")
        if not star_analysis["detected"]:
            weaknesses.append("STAR framework not effectively utilized")
        
        # Generate improvements
        if scores["clarity"] < 0.7:
            improvements.append("Practice structuring answers with clear beginning, middle, and end")
        if scores["depth"] < 0.7:
            improvements.append("Include specific examples, numbers, and concrete details in responses")
        if scores["confidence"] < 0.7:
            improvements.append("Reduce hesitation phrases and speak with more conviction")
        if not star_analysis["detected"]:
            improvements.append(star_analysis["recommendation"])
        if speech_analysis["filler_ratio"] > 0.05:
            improvements.append("Practice replacing filler words with brief pauses")
        
        # Add speech-specific improvements
        improvements.extend(speech_analysis.get("recommendations", []))
        
        # Ensure we have at least 5 improvements
        while len(improvements) < 5:
            improvements.append("Continue practicing to build confidence and fluency")
        
        # Generate sample improved response
        sample_response = self._generate_sample_improved_response(responses[0] if responses else "")
        
        # Generate summary
        summary = self._generate_summary(scores, strengths, weaknesses)
        
        return {
            "strengths": strengths if strengths else ["Good effort in the interview"],
            "weaknesses": weaknesses if weaknesses else ["Continue practicing to improve"],
            "improvements": improvements[:5],  # Limit to 5
            "sample_improved_response": sample_response,
            "summary": summary
        }
    
    def _generate_sample_improved_response(self, original: str) -> str:
        """Generate a sample improved version of a response"""
        if not original:
            return "Example: 'In my previous role as a Software Engineer, I was tasked with optimizing our database queries that were causing performance issues. I analyzed the slow queries, implemented indexing strategies, and refactored the most critical ones. As a result, we reduced query time by 60% and improved overall application performance.'"
        
        # Simple improvement template
        improved = original
        
        # Add structure if missing
        if not any(marker in original.lower() for marker in ["first", "then", "finally"]):
            improved = f"Let me break this down: {original}"
        
        # Add result if missing
        if "result" not in original.lower() and "outcome" not in original.lower():
            improved += " The result was a significant improvement in performance and user satisfaction."
        
        return improved[:300]  # Limit length
    
    def _generate_summary(self, scores: Dict[str, float], strengths: List[str], 
                         weaknesses: List[str]) -> str:
        """Generate evaluation summary"""
        overall = sum(scores.values()) / len(scores)
        
        if overall > 0.8:
            base = "Excellent interview performance. "
        elif overall > 0.6:
            base = "Good interview performance with room for improvement. "
        else:
            base = "Interview performance needs improvement. "
        
        if strengths:
            base += f"Key strengths include: {', '.join(strengths[:2])}. "
        
        if weaknesses:
            base += f"Areas to focus on: {', '.join(weaknesses[:2])}."
        
        return base
    
    def _empty_evaluation(self) -> Dict[str, Any]:
        """Return empty evaluation structure"""
        return {
            "overall_score": 0.0,
            "scores": {k: 0.0 for k in ["clarity", "depth", "confidence", "structure", "domain_knowledge"]},
            "star_analysis": {"detected": False, "recommendation": "Use STAR framework"},
            "speech_analysis": {"filler_ratio": 0.0, "recommendations": []},
            "strengths": [],
            "weaknesses": ["No responses provided"],
            "improvements": ["Provide responses to interview questions"],
            "sample_improved_response": "",
            "summary": "No interview data available",
            "timestamp": datetime.now().isoformat()
        }


