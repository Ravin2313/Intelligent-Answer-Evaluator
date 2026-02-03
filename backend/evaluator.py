import os
import warnings
from dotenv import load_dotenv
import google.generativeai as genai
import re

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # Suppress TensorFlow warnings

# Optional: AI Model
try:
    from sentence_transformers import SentenceTransformer, util
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    print("⚠️ AI model dependencies not installed.")

load_dotenv()

class AnswerEvaluator:
    def __init__(self):
        self.gemini_available = False
        self.hf_available = False
        
        # Initialize Gemini
        try:
            api_key = os.getenv("GEMINI_API_KEY")
            if api_key:
                genai.configure(api_key=api_key)
                self.gemini_model = genai.GenerativeModel('gemini-2.5-flash')
                self.gemini_available = True
                print("✅ Gemini 2.0 Flash initialized successfully")
        except Exception as e:
            print(f"⚠️ Gemini initialization failed: {e}")
        
        # Initialize AI Model (fallback) - Optional
        if HF_AVAILABLE:
            try:
                print("📥 Loading AI evaluation model...")
                self.hf_model = SentenceTransformer('all-MiniLM-L6-v2')
                self.hf_available = True
                print("✅ Model loaded successfully")
            except Exception as e:
                print(f"⚠️ Model initialization failed: {e}")
        else:
            print("ℹ️ AI model not available")
    
    async def evaluate(self, question: str, student_answer: str, reference_answer: str, max_marks: int = 10, subject: str = "General"):
        """Main evaluation function - AI scoring with Gemini enhancement"""
        
        # Step 1: AI Model scoring (Primary)
        if self.hf_available:
            result = self._evaluate_with_ai_model(question, student_answer, reference_answer, max_marks)
            
            # Step 2: Gemini enhancement (Feedback generator)
            if self.gemini_available:
                try:
                    feedback = await self._generate_feedback_with_gemini(
                        question, student_answer, reference_answer, result, subject
                    )
                    result["feedback"] = feedback
                    result["ai_used"] = "AI Model + Gemini Enhancement"
                except Exception as e:
                    print(f"⚠️ Gemini feedback failed: {e}, using basic feedback")
                    result["ai_used"] = "AI Model"
            else:
                result["ai_used"] = "AI Model"
            
            return result
        
        raise Exception("AI model unavailable")
    
    async def _generate_feedback_with_gemini(self, question: str, student_answer: str, reference_answer: str, scores: dict, subject: str = "General"):
        """Generate humanized feedback using Gemini based on HuggingFace scores"""
        
        prompt = f"""You are an answer quality analyzer specializing in {subject}. Analyze the student's answer objectively and provide feedback in third-person perspective.

Subject: {subject}
Question: {question}

Reference Answer: {reference_answer}

Student's Answer: {student_answer}

Evaluation Scores (calculated by AI):
- Total Score: {scores['total_score']}/{scores['max_marks']} ({scores['percentage']}%)
- Concept Coverage: {scores['breakdown']['concept_coverage']} (out of {scores['max_marks'] * 0.3})
- Depth of Explanation: {scores['breakdown']['depth']} (out of {scores['max_marks'] * 0.3})
- Keywords Usage: {scores['breakdown']['keywords']} (out of {scores['max_marks'] * 0.2})
- Logical Flow: {scores['breakdown']['logical_flow']} (out of {scores['max_marks'] * 0.2})

Provide objective feedback about this answer in 3-4 sentences. Use third-person perspective (e.g., "This answer...", "The response...", "The explanation...").

Focus on:
1. What concepts are covered or missing
2. The depth and detail level
3. Important keywords present or absent
4. The logical structure and flow

DO NOT use second person (You, Your). Write as an objective evaluator analyzing the answer.

Feedback:"""

        response = self.gemini_model.generate_content(prompt)
        return response.text.strip()
    
    def _evaluate_with_ai_model(self, question: str, student_answer: str, reference_answer: str, max_marks: int):
        """Evaluate using AI model (semantic similarity based)"""
        
        # Calculate semantic similarity
        ref_embedding = self.hf_model.encode(reference_answer, convert_to_tensor=True)
        student_embedding = self.hf_model.encode(student_answer, convert_to_tensor=True)
        similarity = util.cos_sim(ref_embedding, student_embedding).item()
        
        # Calculate scores based on similarity and length
        base_score = similarity * max_marks
        
        # Length penalty/bonus
        ref_len = len(reference_answer.split())
        student_len = len(student_answer.split())
        length_ratio = min(student_len / ref_len, 1.0) if ref_len > 0 else 0.5
        
        # Keyword matching
        ref_keywords = set(reference_answer.lower().split())
        student_keywords = set(student_answer.lower().split())
        keyword_overlap = len(ref_keywords & student_keywords) / len(ref_keywords) if ref_keywords else 0
        
        # Calculate breakdown
        concept_score = base_score * 0.3
        depth_score = (base_score * length_ratio) * 0.3
        keywords_score = (keyword_overlap * max_marks) * 0.2
        flow_score = (similarity * max_marks) * 0.2
        
        total_score = concept_score + depth_score + keywords_score + flow_score
        
        # Generate basic feedback (will be enhanced by Gemini if available)
        if similarity > 0.8:
            feedback = "This answer demonstrates excellent understanding of the concepts with good coverage of key points."
        elif similarity > 0.6:
            feedback = "This answer shows good understanding but lacks depth and detail in explanation."
        elif similarity > 0.4:
            feedback = "This answer covers basic concepts but misses several important points and keywords."
        else:
            feedback = "This answer shows limited understanding and requires significant improvement in concept coverage."
        
        return {
            "total_score": round(total_score, 2),
            "max_marks": max_marks,
            "percentage": round((total_score / max_marks) * 100, 2),
            "breakdown": {
                "concept_coverage": round(concept_score, 2),
                "depth": round(depth_score, 2),
                "keywords": round(keywords_score, 2),
                "logical_flow": round(flow_score, 2)
            },
            "feedback": feedback
        }
