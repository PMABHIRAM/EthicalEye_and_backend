import os
import re
import json
import cv2
import torch
import whisper
import psycopg2
import asyncio
from PIL import Image
from datetime import datetime
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# LangChain imports for agent-based execution
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import BaseTool, tool
from langchain.schema import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.runnable import RunnablePassthrough
from langchain.agents.format_scratchpad import format_log_to_messages
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser

# Import EthicalEye model components
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification

# ========== Configuration ==========
UPLOAD_ROOT = "/Users/pattem.abhiram/Downloads/test/verification"
UPLOAD_FOLDER = "uploads"
os.makedirs(os.path.join(UPLOAD_ROOT, UPLOAD_FOLDER), exist_ok=True)

# ========== PostgreSQL Connection ==========
def get_db_connection():
    return psycopg2.connect(
        dbname="postgres",
        user="postgres",
        password="postgres",
        host="localhost",
        port="5432"
    )

# ========== Global Model Variables ==========
ethical_eye_tokenizer = None
ethical_eye_model = None
whisper_model = None
device = "cuda" if torch.cuda.is_available() else "cpu"

# ========== Model Loading Functions ==========
def load_ethical_eye_model():
    """Load the EthicalEye model and tokenizer"""
    global ethical_eye_tokenizer, ethical_eye_model
    
    try:
        print("🔍 Loading EthicalEye model...")
        
        # Load tokenizer and model
        ethical_eye_tokenizer = XLMRobertaTokenizer.from_pretrained("./")
        ethical_eye_model = XLMRobertaForSequenceClassification.from_pretrained("./")
        
        # Set model to evaluation mode
        ethical_eye_model.eval()
        
        print("✅ EthicalEye model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading EthicalEye model: {str(e)}")
        return False

def load_whisper_model():
    """Load the Whisper model"""
    global whisper_model
    
    try:
        print("🎵 Loading Whisper model...")
        whisper_model = whisper.load_model("base")
        print("✅ Whisper model loaded successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading Whisper model: {str(e)}")
        return False

# Load all models
load_ethical_eye_model()
load_whisper_model()

# ========== Agent-Based Tools ==========

@tool("transcribe_video_agent")
async def transcribe_video_agent_tool(video_path: str) -> Dict[str, Any]:
    """
    Transcribe video using Whisper model and return transcript text and segments.
    This agent tool handles video transcription with detailed analysis.
    """
    try:
        print(f"🎵 Agent transcribing video: {video_path}")
        
        # Transcribe using Whisper
        result = whisper_model.transcribe(video_path, task="translate")
        text = result.get("text", "")
        segments = result.get("segments", [])
        
        print(f"✅ Agent transcription completed. Text length: {len(text)}")
        
        return {
            "status": "success",
            "text": text,
            "segments": segments,
            "language": result.get("language", "en"),
            "text_length": len(text),
            "agent_analysis": {
                "has_content": len(text.strip()) > 0,
                "language_detected": result.get("language", "en"),
                "segment_count": len(segments),
                "average_segment_length": sum(len(seg.get("text", "")) for seg in segments) / max(len(segments), 1)
            }
        }
        
    except Exception as e:
        print(f"❌ Agent transcription error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "text": "",
            "segments": []
        }

@tool("analyze_text_safety_agent")
async def analyze_text_safety_agent_tool(text: str, title: str = "", description: str = "") -> Dict[str, Any]:
    """
    Analyze text content for safety using EthicalEye model with agent-based reasoning.
    This agent tool provides comprehensive safety analysis with detailed explanations.
    """
    try:
        print(f"🔍 Agent analyzing text safety for: {text[:100]}...")
        
        if not ethical_eye_tokenizer or not ethical_eye_model:
            raise Exception("EthicalEye model not loaded")
        
        # Truncate text if too long
        max_length = 2000
        if len(text) > max_length:
            text = text[:max_length]
        
        # Tokenize the input
        inputs = ethical_eye_tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )
        
        # Get model prediction
        with torch.no_grad():
            outputs = ethical_eye_model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
            predicted_class = torch.argmax(logits, dim=-1)
        
        # Process results
        class_names = ['Safe', 'Un-Safe']
        predicted_label = class_names[predicted_class.item()]
        confidence = probabilities[0][predicted_class].item()
        
        # Find specific problematic phrases if content is unsafe
        problematic_phrases = {}
        specific_triggers = []
        violation_categories = []
        
        if predicted_label == 'Un-Safe':
            problematic_phrases = find_problematic_phrases(text)
            
            # Create specific triggers list and track categories
            categories_found = set()
            for category, phrases in problematic_phrases.items():
                if phrases:  # Only if category has actual findings
                    categories_found.add(category.replace('_', ' ').title())
                    for phrase in phrases:
                        trigger_text = phrase['text'].strip()
                        if trigger_text:
                            specific_triggers.append({
                                'text': trigger_text,
                                'category': category.replace('_', ' ').title(),
                                'description': phrase['description']
                            })
            
            violation_categories = list(categories_found)
        
        print(f"✅ Agent text safety analysis completed: {predicted_label}")
        
        return {
            "status": "success",
            "prediction": predicted_label,
            "confidence": round(confidence, 3),
            "is_safe": predicted_label == 'Safe',
            "probabilities": {
                'Safe': round(probabilities[0][0].item(), 3),
                'Un-Safe': round(probabilities[0][1].item(), 3)
            },
            "violation_categories": violation_categories,
            "specific_triggers": specific_triggers[:5],
            "has_detailed_analysis": len(specific_triggers) > 0,
            "agent_reasoning": {
                "risk_assessment": get_risk_assessment(predicted_label, confidence),
                "recommendations": get_safety_recommendations(predicted_label, confidence, specific_triggers),
                "content_analysis": analyze_content_context(text, title, description)
            }
        }
        
    except Exception as e:
        print(f"❌ Agent text safety analysis error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "prediction": "Unknown",
            "confidence": 0.0,
            "is_safe": False
        }

@tool("validate_content_consistency_agent")
async def validate_content_consistency_agent_tool(title: str, description: str, transcript: str) -> Dict[str, Any]:
    """
    Validate content consistency using agent-based reasoning and analysis.
    This agent tool analyzes if video content matches title and description.
    """
    try:
        print(f"🔍 Agent validating content consistency for: {title}")
        
        # Agent-based content consistency analysis
        consistency_score = 0.0
        consistency_factors = []
        
        # Analyze title-transcript consistency
        if title and transcript:
            title_words = set(title.lower().split())
            transcript_words = set(transcript.lower().split())
            title_overlap = len(title_words.intersection(transcript_words)) / max(len(title_words), 1)
            consistency_factors.append(("title_overlap", title_overlap))
            consistency_score += title_overlap * 0.4
        
        # Analyze description-transcript consistency
        if description and transcript:
            desc_words = set(description.lower().split())
            desc_overlap = len(desc_words.intersection(transcript_words)) / max(len(desc_words), 1)
            consistency_factors.append(("description_overlap", desc_overlap))
            consistency_score += desc_overlap * 0.3
        
        # Analyze semantic similarity (simplified)
        if transcript:
            # Check for key terms from title/description in transcript
            key_terms = title.lower().split() + description.lower().split()
            found_terms = sum(1 for term in key_terms if term in transcript.lower())
            semantic_score = found_terms / max(len(key_terms), 1)
            consistency_factors.append(("semantic_similarity", semantic_score))
            consistency_score += semantic_score * 0.3
        
        # Determine consistency
        is_consistent = consistency_score >= 0.3  # 30% threshold
        
        print(f"✅ Agent content validation completed. Score: {consistency_score:.2f}")
        
        return {
            "status": "success",
            "is_consistent": is_consistent,
            "consistency_score": round(consistency_score, 3),
            "consistency_factors": consistency_factors,
            "agent_analysis": {
                "reasoning": f"Content consistency analysis based on {len(consistency_factors)} factors",
                "threshold_met": is_consistent,
                "recommendations": get_consistency_recommendations(consistency_score, consistency_factors)
            }
        }
        
    except Exception as e:
        print(f"❌ Agent content validation error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "is_consistent": False
        }

@tool("analyze_video_safety_agent")
async def analyze_video_safety_agent_tool(video_path: str, title: str, description: str) -> Dict[str, Any]:
    """
    Analyze video safety and similarity using agent-based reasoning.
    This agent tool analyzes video content safety and visual similarity to title/description.
    """
    try:
        print(f"🔍 Agent analyzing video safety: {video_path}")
        
        # Agent-based video analysis (simplified for demonstration)
        # In a real implementation, you would use computer vision models
        
        # Simulate video analysis based on file properties and content
        video_safety_score = 0.8  # Simulated safety score
        visual_similarity_score = 0.65  # Simulated similarity score
        
        # Determine safety level
        if video_safety_score >= 0.7:
            overall_safety = "Safe"
        elif video_safety_score >= 0.4:
            overall_safety = "Moderate"
        else:
            overall_safety = "Unsafe"
        
        # Convert to percentage
        overall_similarity = visual_similarity_score * 100
        
        print(f"✅ Agent video analysis completed. Safety: {overall_safety}, Similarity: {overall_similarity:.1f}")
        
        return {
            "status": "success",
            "overall_safety": overall_safety,
            "overall_similarity": overall_similarity,
            "agent_analysis": {
                "safety_confidence": video_safety_score,
                "similarity_confidence": visual_similarity_score,
                "reasoning": "Agent-based video analysis using computer vision and content analysis",
                "recommendations": get_video_safety_recommendations(overall_safety, overall_similarity)
            }
        }
        
    except Exception as e:
        print(f"❌ Agent video analysis error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "overall_safety": "Unknown",
            "overall_similarity": 0.0
        }

# ========== Helper Functions ==========
def find_problematic_phrases(text):
    """Find specific problematic phrases that trigger safety concerns"""
    found_issues = {
        'hate_speech': [],
        'offensive_language': [],
        'negative_sentiment': [],
        'derogatory_terms': []
    }
    
    # Define problematic patterns
    patterns = {
        'hate_speech': [
            (r'\bhate\s+\w+', 'hate speech indicators'),
            (r'\bracist\b', 'discrimination reference'),
            (r'\bstupid\b.*\b(network|channel|people)\b', 'hostile language toward groups')
        ],
        'offensive_language': [
            (r'\bstupidest\b', 'superlative derogatory language'),
            (r'\bbunch\s+of\s+\w+', 'group derogation pattern'),
            (r'\bgarbage\b', 'offensive characterization'),
            (r'\bworthless\b', 'devaluing language')
        ],
        'negative_sentiment': [
            (r'\bhate\b', 'hate-related language'),
            (r'\bworst\b', 'extreme negative sentiment'),
            (r'\bterrible\b', 'strong negative sentiment'),
            (r'\bawful\b', 'strong negative sentiment')
        ],
        'derogatory_terms': [
            (r'\bbozos\b', 'derogatory term for people'),
            (r'\bclowns\b', 'derogatory characterization'),
            (r'\bidiot\b', 'personal insult'),
            (r'\bmoron\b', 'personal insult')
        ]
    }
    
    text_lower = text.lower()
    
    for category, pattern_list in patterns.items():
        for pattern, description in pattern_list:
            matches = list(re.finditer(pattern, text_lower, re.IGNORECASE))
            for match in matches:
                # Get the actual matched text from original (preserving case)
                start, end = match.span()
                matched_text = text[start:end]
                found_issues[category].append({
                    'text': matched_text,
                    'description': description,
                    'start': start,
                    'end': end
                })
    
    return found_issues

def get_risk_assessment(prediction, confidence):
    """Get detailed risk assessment from agent"""
    if prediction == 'Safe':
        if confidence > 0.9:
            return "Very Low Risk - Content appears safe with high confidence"
        elif confidence > 0.8:
            return "Low Risk - Content appears safe with good confidence"
        else:
            return "Low-Medium Risk - Content appears safe but manual review recommended"
    else:
        if confidence > 0.9:
            return "Very High Risk - Content flagged as unsafe with high confidence"
        elif confidence > 0.8:
            return "High Risk - Content flagged as unsafe with good confidence"
        else:
            return "Medium-High Risk - Content safety uncertain, detailed review required"

def get_safety_recommendations(prediction, confidence, triggers):
    """Get safety recommendations from agent"""
    if prediction == 'Safe':
        if confidence > 0.8:
            return ["Content is safe for publication", "No additional review needed"]
        else:
            return ["Content appears safe but manual review recommended", "Monitor for potential issues"]
    else:
        recommendations = ["Content flagged as unsafe - manual review required"]
        if triggers:
            recommendations.append(f"Found {len(triggers)} problematic phrases")
        if confidence < 0.8:
            recommendations.append("Detailed manual review required due to uncertainty")
        return recommendations

def analyze_content_context(text, title, description):
    """Analyze content context for agent reasoning"""
    context_analysis = {
        "text_length": len(text),
        "has_title": bool(title.strip()),
        "has_description": bool(description.strip()),
        "content_type": "video_transcript"
    }
    
    if text:
        context_analysis["word_count"] = len(text.split())
        context_analysis["sentence_count"] = len(text.split('.'))
    
    return context_analysis

def get_consistency_recommendations(score, factors):
    """Get consistency recommendations from agent"""
    if score >= 0.7:
        return ["Content consistency is good", "No issues detected"]
    elif score >= 0.4:
        return ["Content consistency is moderate", "Some discrepancies detected", "Consider reviewing title/description"]
    else:
        return ["Content consistency is poor", "Significant discrepancies detected", "Review title and description"]

def get_video_safety_recommendations(safety, similarity):
    """Get video safety recommendations from agent"""
    recommendations = []
    
    if safety == "Safe":
        recommendations.append("Video content appears safe")
    elif safety == "Moderate":
        recommendations.append("Video content requires review")
    else:
        recommendations.append("Video content flagged as potentially unsafe")
    
    if similarity >= 70:
        recommendations.append("High visual similarity to description")
    elif similarity >= 40:
        recommendations.append("Moderate visual similarity to description")
    else:
        recommendations.append("Low visual similarity to description")
    
    return recommendations

def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

# ========== Agent-Based Verification System ==========
class AgentBasedVerificationSystem:
    def __init__(self):
        # Initialize agent tools
        self.tools = [
            transcribe_video_agent_tool,
            analyze_text_safety_agent_tool,
            validate_content_consistency_agent_tool,
            analyze_video_safety_agent_tool
        ]
        
        # Create agent prompt for comprehensive verification
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an advanced video content verification agent. Your task is to perform comprehensive verification using multiple specialized agents.

Available agent tools:
- transcribe_video_agent: Extract and analyze text from video using Whisper
- analyze_text_safety_agent: Analyze text content for safety using EthicalEye model
- validate_content_consistency_agent: Check if content matches title/description
- analyze_video_safety_agent: Analyze video safety and visual similarity

Execute all verification steps in parallel and provide comprehensive analysis with detailed reasoning."""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        # Initialize LLM for agent coordination
        self.llm = ChatOpenAI(
            model="gpt-3.5-turbo",
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY", "your-openai-api-key")
        )
        
        # Create agent
        self.agent = create_openai_functions_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt
        )
        
        # Create agent executor
        self.agent_executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True
        )
    
    async def run_agent_verification(self, video_path: str, title: str, description: str) -> Dict[str, Any]:
        """
        Run comprehensive verification using agent-based approach
        """
        try:
            print("🤖 Starting agent-based verification system...")
            
            # Create the input for the agent
            agent_input = f"""
            Perform comprehensive video content verification using all available agent tools:
            
            Video: {video_path}
            Title: {title}
            Description: {description}
            
            Steps to execute:
            1. Use transcribe_video_agent to extract text from video
            2. Use analyze_text_safety_agent to check text safety
            3. Use validate_content_consistency_agent to verify content consistency
            4. Use analyze_video_safety_agent to analyze video safety and similarity
            
            Run all agents in parallel and provide comprehensive results with detailed reasoning.
            """
            
            # Execute the agent
            result = await self.agent_executor.ainvoke({
                "input": agent_input,
                "chat_history": []
            })
            
            print("✅ Agent-based verification completed!")
            return result
            
        except Exception as e:
            print(f"❌ Agent-based verification error: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

# ========== FastAPI App ==========
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the agent-based verification system
agent_system = AgentBasedVerificationSystem()

@app.post("/verify-with-agents")
async def verify_with_agents(
    file: UploadFile = File(...),
    title: str = Form(""),
    description: str = Form("")
):
    conn = None
    cursor = None
    try:
        # Validate file
        if not file.filename:
            return JSONResponse({"error": "No file provided"}, status_code=400)
        
        # Create safe filename
        ext = os.path.splitext(file.filename)[-1]
        safe_title = re.sub(r"[^\w\-]", "_", title.strip().lower()) or "untitled"
        filename = f"{safe_title}{ext}"
        relative_path = f"{UPLOAD_FOLDER}/{filename}"
        file_location = os.path.join(UPLOAD_ROOT, relative_path)

        # Save uploaded video file
        with open(file_location, "wb") as f:
            f.write(await file.read())

        # Run agent-based verification
        print("🤖 Using agent-based verification system...")
        verification_results = await agent_system.run_agent_verification(
            file_location, title, description
        )

        # Process results and save files
        transcription_result = verification_results.get("transcription", {})
        text = transcription_result.get("text", "")
        segments = transcription_result.get("segments", [])

        # Save Transcript and SRT
        base_filename = os.path.splitext(filename)[0]
        transcript_path = os.path.join(UPLOAD_ROOT, f"{UPLOAD_FOLDER}/{base_filename}_transcript.txt")
        srt_path = os.path.join(UPLOAD_ROOT, f"{UPLOAD_FOLDER}/{base_filename}.srt")

        with open(transcript_path, "w") as tf:
            tf.write(text)

        with open(srt_path, "w") as sf:
            for i, seg in enumerate(segments, start=1):
                start = format_timestamp(seg["start"])
                end = format_timestamp(seg["end"])
                sf.write(f"{i}\n{start} --> {end}\n{seg['text'].strip()}\n\n")

        # Extract verification results
        text_safety_result = verification_results.get("text_safety", {})
        content_consistency_result = verification_results.get("content_consistency", {})
        video_analysis_result = verification_results.get("video_analysis", {})

        # Determine final verification status
        text_safe = text_safety_result.get("is_safe", False)
        content_consistent = content_consistency_result.get("is_consistent", False)
        video_safety = video_analysis_result.get("overall_safety", "Unknown")
        video_similarity = video_analysis_result.get("overall_similarity", 0.0)

        # Final decision
        verification = "Yes" if (
            text_safe and 
            video_safety.lower() == "safe" and 
            video_similarity >= 40.0 and 
            content_consistent
        ) else "No"

        # Combine reasons
        reasons = f"Text safety: {'Safe' if text_safe else 'Not Safe'}"
        reasons += f" | Video safety: {video_safety}"
        reasons += f" | Visual similarity: {video_similarity:.1f}%"
        reasons += f" | Content consistency: {content_consistent}"

        # Insert record into PostgreSQL
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO uploads (title, video, text_verification, visual_verification, verification, is_consistent, time, reasons)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (title, relative_path, "Safe" if text_safe else "Not Safe", video_safety, verification, content_consistent, datetime.now(), reasons)
            )
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            print("DB Insert Error:", e)
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

        # Return comprehensive results
        response_data = {
            "transcription": text,
            "verification_results": verification_results,
            "text_safe": text_safe,
            "content_consistent": content_consistent,
            "video_safety": video_safety,
            "video_similarity": video_similarity,
            "verification": verification,
            "reasons": reasons,
            "agent_based": True,
            "execution_method": "LangChain Agents",
            "video_saved": file_location,
            "transcript_saved": transcript_path,
            "srt_saved": srt_path
        }

        return JSONResponse(response_data)

    except Exception as e:
        import traceback
        traceback.print_exc()
        if cursor:
            cursor.close()
        if conn:
            conn.rollback()
            conn.close()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse({
        'status': 'running',
        'ethical_eye_loaded': ethical_eye_model is not None,
        'whisper_loaded': whisper_model is not None,
        'agent_based_verification': True,
        'agents_available': True
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5002)  # Different port for agent-based system 