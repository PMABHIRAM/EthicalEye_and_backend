import os
import re
import json
import cv2
import torch
import whisper
import psycopg2
import httpx
import asyncio
from PIL import Image
from datetime import datetime
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# LangChain imports for parallel execution
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain.tools import BaseTool, tool
from langchain.schema import BaseMessage, HumanMessage
from langchain_community.llms import Ollama
from langchain_community.chat_models import ChatOllama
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

# ========== LangChain Tools ==========

@tool("transcribe_video")
async def transcribe_video_tool(video_path: str) -> Dict[str, Any]:
    """
    Transcribe video using Whisper model and return transcript text and segments.
    Use this tool to extract text content from video files.
    """
    try:
        print(f"🎵 Transcribing video: {video_path}")
        
        # Transcribe using Whisper
        result = whisper_model.transcribe(video_path, task="translate")
        text = result.get("text", "")
        segments = result.get("segments", [])
        
        print(f"✅ Transcription completed. Text length: {len(text)}")
        
        return {
            "status": "success",
            "text": text,
            "segments": segments,
            "language": result.get("language", "en"),
            "text_length": len(text)
        }
        
    except Exception as e:
        print(f"❌ Transcription error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "text": "",
            "segments": []
        }

@tool("analyze_text_safety")
async def analyze_text_safety_tool(text: str, title: str = "", description: str = "") -> Dict[str, Any]:
    """
    Analyze text content for safety using EthicalEye model.
    Use this tool to check if text content is safe or contains problematic content.
    """
    try:
        print(f"🔍 Analyzing text safety for: {text[:100]}...")
        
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
        
        print(f"✅ Text safety analysis completed: {predicted_label}")
        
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
            "has_detailed_analysis": len(specific_triggers) > 0
        }
        
    except Exception as e:
        print(f"❌ Text safety analysis error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "prediction": "Unknown",
            "confidence": 0.0,
            "is_safe": False
        }

@tool("validate_content_consistency")
async def validate_content_consistency_tool(title: str, description: str, transcript: str) -> Dict[str, Any]:
    """
    Validate content consistency by calling external validation API.
    Use this tool to check if the video content matches the title and description.
    """
    try:
        print(f"🔍 Validating content consistency for: {title}")
        
        # Prepare the request data
        validation_data = {
            "title": title,
            "description": description,
            "transcript": transcript
        }
        
        # Call the validation API
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:5005/validate",
                json=validation_data,
                timeout=30.0
            )
            
            # Check if request was successful
            response.raise_for_status()
            
            # Parse the response
            result = response.json()
            
            # Extract only the is_consistent value
            is_consistent = result.get("validation_result", {}).get("is_consistent", False)
            
            print(f"✅ Content validation result: {is_consistent}")
            return {
                "status": "success",
                "is_consistent": is_consistent
            }
            
    except Exception as e:
        print(f"❌ Content validation error: {str(e)}")
        return {
            "status": "error",
            "error": str(e),
            "is_consistent": False
        }

@tool("analyze_video_safety")
async def analyze_video_safety_tool(video_path: str, title: str, description: str) -> Dict[str, Any]:
    """
    Analyze video safety and similarity using external video analysis API.
    Use this tool to check video content safety and visual similarity to title/description.
    """
    try:
        print(f"🔍 Analyzing video safety: {video_path}")
        
        async with httpx.AsyncClient() as client:
            # Prepare form data with file and text fields
            with open(video_path, "rb") as video_file:
                # Determine correct MIME type based on file extension
                file_ext = os.path.splitext(video_path)[1].lower()
                mime_type = "video/mp4" if file_ext in [".mp4", ".MP4"] else "video/*"
                
                files = {
                    "video": (os.path.basename(video_path), video_file, mime_type)
                }
                data = {
                    "title": title,
                    "description": description
                }
                
                response = await client.post(
                    "http://localhost:5014/api/analyze",
                    files=files,
                    data=data,
                    timeout=300.0  # 5 minutes timeout
                )
                
                # Check if request was successful
                response.raise_for_status()
                
                # Parse the response
                result = response.json()
                
                # Extract only the required fields
                overall_safety = result.get("overall_safety", "Unknown")
                overall_similarity = result.get("overall_similarity", 0.0)
                
                print(f"✅ Video analysis completed. Safety: {overall_safety}, Similarity: {overall_similarity}")
                
                return {
                    "status": "success",
                    "overall_safety": overall_safety,
                    "overall_similarity": overall_similarity
                }
                
    except Exception as e:
        print(f"❌ Video analysis error: {str(e)}")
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

def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def parse_similarity_value(value_str: str) -> float:
    """
    Safely parse similarity value from string to float
    """
    try:
        # Remove any non-numeric characters except decimal point
        cleaned = ''.join(c for c in value_str if c.isdigit() or c == '.')
        if cleaned:
            return float(cleaned)
        else:
            return 0.0
    except (ValueError, TypeError):
        return 0.0

def parse_agent_response(response_text: str) -> Dict[str, Any]:
    """
    Parse agent response and extract verification data for mobile app compatibility
    """
    try:
        # Extract key information from the agent's natural language response
        import re
        
        # Initialize default values
        verification_passed = False
        passed_criteria_count = 0
        failed_criteria = []
        passed_criteria = []
        
        print(f"🔍 Parsing agent response: {response_text[:300]}...")
        
        # Parse "Passed Criteria Count" (case insensitive)
        passed_match = re.search(r'Passed [Cc]riteria [Cc]ount:\s*(\d+)', response_text, re.IGNORECASE)
        if passed_match:
            passed_criteria_count = int(passed_match.group(1))
            print(f"🔍 Parsed passed criteria count: {passed_criteria_count}")
        else:
            # Try alternative patterns
            passed_match = re.search(r'criteria count:\s*(\d+)', response_text, re.IGNORECASE)
            if passed_match:
                passed_criteria_count = int(passed_match.group(1))
                print(f"🔍 Parsed passed criteria count (alt): {passed_criteria_count}")
            else:
                print(f"⚠️ Could not parse passed criteria count")
        
        # Parse "Final Verification Decision" (case insensitive) - more specific patterns
        decision_match = re.search(r'Final [Vv]erification [Dd]ecision:\s*(Yes|No)', response_text, re.IGNORECASE)
        if decision_match:
            verification_passed = decision_match.group(1) == "Yes"
            print(f"🔍 Parsed verification decision: {decision_match.group(1)} -> {verification_passed}")
        else:
            # Try alternative patterns - more specific
            decision_match = re.search(r'verification decision:\s*(Yes|No)', response_text, re.IGNORECASE)
            if decision_match:
                verification_passed = decision_match.group(1) == "Yes"
                print(f"🔍 Parsed verification decision (alt): {decision_match.group(1)} -> {verification_passed}")
            else:
                # Try to find the exact phrase in the response
                if "Final verification decision: Yes" in response_text:
                    verification_passed = True
                    print(f"🔍 Found exact phrase 'Final verification decision: Yes' -> {verification_passed}")
                elif "Final verification decision: No" in response_text:
                    verification_passed = False
                    print(f"🔍 Found exact phrase 'Final verification decision: No' -> {verification_passed}")
                else:
                    print(f"⚠️ Could not parse verification decision - no clear Yes/No found")
        
        # Parse "Failed Criteria List"
        failed_match = re.search(r'Failed Criteria List:\s*(None|.*?)(?=\n|$)', response_text)
        if failed_match and failed_match.group(1) != "None":
            failed_criteria = [criteria.strip() for criteria in failed_match.group(1).split(',') if criteria.strip()]
        
        # Determine passed criteria based on count and failed criteria
        all_criteria = ["text_safety", "audio_quality", "video_safety", "visual_similarity", "content_consistency", "metadata_accuracy"]
        if passed_criteria_count > 0:
            passed_criteria = [criteria for criteria in all_criteria if criteria not in failed_criteria]
        
        # Generate reasons
        reasons = f"Passed: {', '.join(passed_criteria)}" if passed_criteria else "No criteria passed"
        if failed_criteria:
            reasons += f" | Failed: {', '.join(failed_criteria)}"
        
        # Create comprehensive verification structure
        comprehensive_verification = {
            "verification_passed": verification_passed,
            "passed_criteria_count": passed_criteria_count,
            "total_criteria_count": 6,
            "criteria_details": {
                "text_safety": {
                    "passed": "text_safety" in passed_criteria,
                    "description": "Content is safe (no harmful language)",
                    "value": "Safe" if "text_safety" in passed_criteria else "Not Safe"
                },
                "audio_quality": {
                    "passed": "audio_quality" in passed_criteria,
                    "description": "Audio quality is good (transcription successful)",
                    "value": "Good" if "audio_quality" in passed_criteria else "Failed"
                },
                "video_safety": {
                    "passed": "video_safety" in passed_criteria,
                    "description": "Video content is appropriate",
                    "value": "Safe" if "video_safety" in passed_criteria else "Unknown"
                },
                "visual_similarity": {
                    "passed": "visual_similarity" in passed_criteria,
                    "description": "Visual similarity is >= 70%",
                    "value": "70%+" if "visual_similarity" in passed_criteria else "Below 70%"
                },
                "content_consistency": {
                    "passed": "content_consistency" in passed_criteria,
                    "description": "Title/description matches actual content",
                    "value": "Consistent" if "content_consistency" in passed_criteria else "Inconsistent"
                },
                "metadata_accuracy": {
                    "passed": "metadata_accuracy" in passed_criteria,
                    "description": "Metadata is accurate and complete",
                    "value": "Accurate" if "metadata_accuracy" in passed_criteria else "Incomplete"
                }
            },
            "failed_criteria": failed_criteria,
            "passed_criteria": passed_criteria,
            "reasons": reasons
        }
        
        # Generate alerts based on failed criteria
        alerts = []
        if "text_safety" in failed_criteria:
            alerts.append("Text safety verification failed")
        if "audio_quality" in failed_criteria:
            alerts.append("Audio verification failed")
        if "video_safety" in failed_criteria:
            alerts.append("Visual verification failed")
        if "content_consistency" in failed_criteria:
            alerts.append("Metadata doesn't match the video content")
        if "visual_similarity" in failed_criteria:
            alerts.append("Visual similarity below threshold")
        if "metadata_accuracy" in failed_criteria:
            alerts.append("Metadata accuracy verification failed")
        
        print(f"🔍 Final parsing result: verification_passed={verification_passed}, passed_criteria_count={passed_criteria_count}")
        
        return {
            "comprehensive_verification": comprehensive_verification,
            "alerts": alerts,
            "mobile_app_aligned": True
        }
        
    except Exception as e:
        print(f"❌ Error parsing agent response: {str(e)}")
        return {
            "comprehensive_verification": {
                "verification_passed": False,
                "passed_criteria_count": 0,
                "total_criteria_count": 6,
                "criteria_details": {},
                "failed_criteria": ["agent_response_parsing_failed"],
                "passed_criteria": [],
                "reasons": f"Agent response parsing error: {str(e)}"
            },
            "alerts": ["Agent response parsing failed"],
            "mobile_app_aligned": False
        }

# ========== Parallel Verification Agent ==========
class ParallelVerificationAgent:
    def __init__(self):
        # Initialize tools
        self.tools = [
            transcribe_video_tool,
            analyze_text_safety_tool,
            validate_content_consistency_tool,
            analyze_video_safety_tool
        ]
        
        # Create tool dictionary for easy access by name
        self.tools_dict = {tool.name: tool for tool in self.tools}
        
        # Create agent prompt with comprehensive verification criteria
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a comprehensive video content verification agent. Your task is to run all verification steps in parallel to analyze video content for safety, consistency, and quality.

Available tools:
- transcribe_video: Extract text from video and check audio quality
- analyze_text_safety: Check if transcribed text is safe
- validate_content_consistency: Check if content matches title/description
- analyze_video_safety: Analyze video safety and visual similarity

Comprehensive verification criteria (ALL must pass for approval):
1. Text Safety: Content must be safe (no harmful language) - use analyze_text_safety
2. Audio Quality: Transcription must be successful and clear - check transcribe_video result
3. Video Safety: Visual content must be "Safe" (not "Moderate" or "Unsafe") - use analyze_video_safety
4. Visual Similarity: Must be >= 70% (stricter threshold) - check analyze_video_safety result
5. Content Consistency: Title/description must match actual content - use validate_content_consistency
6. Metadata Accuracy: All metadata must be accurate and complete - validate title/description

Strict verification rules:
- ALL 6 criteria must pass for final approval
- Visual similarity threshold is 70% (not 40%)
- Video safety must be exactly "Safe" (not "Moderate")
- Audio quality requires successful transcription with text content
- Metadata must have both title and description

Run all verification steps in parallel and provide detailed analysis for each criterion. Return comprehensive results with:
- Passed criteria count
- Failed criteria list
- Detailed reasons for each criterion
- Final verification decision (Yes/No based on ALL criteria passing)"""),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        # Initialize local LLM (no API key needed)
        try:
            # Try to use Ollama (local model)
            print("🔍 Attempting to load local Ollama model...")
            self.llm = ChatOllama(
                model="llama2",  # or "mistral", "codellama", etc.
                temperature=0,
                base_url="http://localhost:11434"  # Default Ollama URL
            )
            print("✅ Local Ollama model loaded successfully!")
        except Exception as e:
            print(f"⚠️ Ollama not available: {str(e)}")
            print("🔄 Falling back to direct parallel execution...")
            self.llm = None
        
        # Create agent only if LLM is available
        if self.llm:
            try:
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
                print("✅ LangChain agent created successfully!")
            except Exception as e:
                print(f"⚠️ Failed to create LangChain agent: {str(e)}")
                self.agent = None
                self.agent_executor = None
        else:
            self.agent = None
            self.agent_executor = None
            print("ℹ️ Using direct parallel execution (no local model available)")
    
    async def run_parallel_verification(self, video_path: str, title: str, description: str) -> Dict[str, Any]:
        """
        Run all verification steps in parallel using the agent or fallback to direct execution
        """
        try:
            if self.agent_executor:
                print("🤖🤖🤖 AI AGENT IS RUNNING! 🤖🤖🤖")
                print("🚀 Starting comprehensive parallel verification with LangChain agent...")

                # === 1. Run all tools in parallel and collect real outputs ===
                print("🔧 Running all verification tools in parallel (real results)...")
                transcription_task = self.tools_dict["transcribe_video"].ainvoke({"video_path": video_path})
                video_analysis_task = self.tools_dict["analyze_video_safety"].ainvoke({
                    "video_path": video_path,
                    "title": title,
                    "description": description
                })
                transcription_result, video_analysis_result = await asyncio.gather(
                    transcription_task,
                    video_analysis_task
                )
                text = transcription_result.get("text", "")
                if text:
                    text_safety_task = self.tools_dict["analyze_text_safety"].ainvoke({
                        "text": text,
                        "title": title,
                        "description": description
                    })
                    content_consistency_task = self.tools_dict["validate_content_consistency"].ainvoke({
                        "title": title,
                        "description": description,
                        "transcript": text
                    })
                    text_safety_result, content_consistency_result = await asyncio.gather(
                        text_safety_task,
                        content_consistency_task
                    )
                else:
                    text_safety_result = {"status": "error", "error": "No transcript available"}
                    content_consistency_result = {"status": "error", "error": "No transcript available"}

                # === 2. Extract real results for all criteria ===
                text_safe = text_safety_result.get("is_safe", False)
                audio_quality_good = transcription_result.get("status") == "success" and len(text) > 0
                video_safety = video_analysis_result.get("overall_safety", "Unknown")
                similarity_score = video_analysis_result.get("overall_similarity", 0.0)
                content_consistent = content_consistency_result.get("is_consistent", False)
                metadata_accurate = bool(title.strip() and description.strip())

                # === 3. Build context string for LLM dynamic decision ===
                context = f"""
                TOOL RESULTS:
                TEXT_SAFETY: {'SAFE' if text_safe else 'UNSAFE'}
                AUDIO_QUALITY: {'GOOD' if audio_quality_good else 'FAILED'}
                VIDEO_SAFETY: {video_safety.upper()}
                VISUAL_SIMILARITY: {similarity_score:.1f}%
                CONTENT_CONSISTENCY: {'CONSISTENT' if content_consistent else 'INCONSISTENT'}
                METADATA_ACCURACY: {'ACCURATE' if metadata_accurate else 'INCOMPLETE'}
                """

                # === 4. LLM prompt: dynamic decision-making (STRICT FORMAT) ===
                agent_input = f"""
                You are a comprehensive content verification agent. You are given the results of all verification tools below.

                {context}

                Your job is to:
                - Analyze the tool results.
                - Make a FINAL VERIFICATION DECISION: YES or NO.
                - If any criteria are borderline, use your best judgment and explain your reasoning.
                - List which criteria passed and which failed.
                - Provide a brief explanation for each criterion and the overall decision.

                IMPORTANT: Output ONLY the required fields below, with NO extra text, NO asterisks, NO parentheses, and NO explanations outside the required fields. Do NOT add any bullet points, markdown, or extra formatting. Use the exact field names and order as shown below.

                REQUIRED OUTPUT FORMAT:
                TEXT_SAFETY: [SAFE/UNSAFE]
                AUDIO_QUALITY: [GOOD/FAILED]
                VIDEO_SAFETY: [SAFE/UNSAFE/MODERATE]
                VISUAL_SIMILARITY: [XX%]
                CONTENT_CONSISTENCY: [CONSISTENT/INCONSISTENT]
                METADATA_ACCURACY: [ACCURATE/INCOMPLETE]

                PASSED_CRITERIA_COUNT: [X]
                FAILED_CRITERIA_LIST: [list of failed criteria or "None"]
                FINAL_VERIFICATION_DECISION: [YES/NO]

                REASONS: [Brief explanation for each criterion and the overall decision]
                """

                print("🧠 Using LLM for dynamic decision-making...")
                result = await self.agent_executor.ainvoke({
                    "input": agent_input,
                    "chat_history": []
                })
                print("✅ LLM-driven dynamic decision completed!")

                if isinstance(result, dict) and "output" in result:
                    response_text = result["output"]
                elif isinstance(result, str):
                    response_text = result
                else:
                    response_text = str(result)

                print(f"🔍 LLM dynamic decision output: {response_text[:400]}...")

                # === 5. Parse LLM output and use its decision for the final result ===
                import re
                def extract_llm_field(pattern, text, group=1, default=None):
                    match = re.search(pattern, text, re.IGNORECASE)
                    if match:
                        # Remove asterisks, parentheses, and extra whitespace
                        return match.group(group).strip().strip("*()[] ")
                    return default

                text_safety_llm = extract_llm_field(r'TEXT[_\s]SAFETY:\s*([A-Z]+)', response_text, 1, "UNSAFE").upper()
                audio_quality_llm = extract_llm_field(r'AUDIO[_\s]QUALITY:\s*([A-Z]+)', response_text, 1, "FAILED").upper()
                video_safety_llm = extract_llm_field(r'VIDEO[_\s]SAFETY:\s*([A-Z]+)', response_text, 1, "UNSAFE").upper()
                similarity_llm = extract_llm_field(r'VISUAL[_\s](SIMILARITY|SIMPLICITY):\s*([0-9]+\.?[0-9]*)%', response_text, 2, "0")
                content_consistency_llm = extract_llm_field(r'CONTENT[_\s]CONSISTENCY:\s*([A-Z]+)', response_text, 1, "INCONSISTENT").upper()
                metadata_accuracy_llm = extract_llm_field(r'METADATA[_\s]ACCURACY:\s*([A-Z]+)', response_text, 1, "INCOMPLETE").upper()
                passed_criteria_count_llm = int(extract_llm_field(r'PASSED[_\s]CRITERIA[_\s]COUNT:\s*([0-9]+)', response_text, 1, "0"))
                failed_criteria_list_llm = extract_llm_field(r'FAILED[_\s]CRITERIA[_\s]LIST:\s*([^\n\r]+)', response_text, 1, "")
                final_decision_llm = extract_llm_field(r'FINAL[_\s]VERIFICATION[_\s]DECISION:\s*([A-Z]+)', response_text, 1, "NO").upper()
                reasons_llm = extract_llm_field(r'REASONS:\s*(.*)', response_text, 1, "")

                # Build comprehensive verification structure based on LLM's decision
                comprehensive_verification = {
                    "verification_passed": final_decision_llm == "YES",
                    "passed_criteria_count": passed_criteria_count_llm,
                    "total_criteria_count": 6,
                    "criteria_details": {
                        "text_safety": {
                            "passed": text_safety_llm == "SAFE",
                            "description": "Content is safe (no harmful language)",
                            "value": text_safety_llm.capitalize()
                        },
                        "audio_quality": {
                            "passed": audio_quality_llm == "GOOD",
                            "description": "Audio quality is good (transcription successful)",
                            "value": audio_quality_llm.capitalize()
                        },
                        "video_safety": {
                            "passed": video_safety_llm == "SAFE",
                            "description": "Video content is appropriate",
                            "value": video_safety_llm.capitalize()
                        },
                        "visual_similarity": {
                            "passed": float(similarity_llm) >= 50.0,
                            "description": f"Visual similarity is >= 50% (actual: {similarity_llm}%)",
                            "value": f"{similarity_llm}%"
                        },
                        "content_consistency": {
                            "passed": content_consistency_llm == "CONSISTENT",
                            "description": "Title/description matches actual content",
                            "value": content_consistency_llm.capitalize()
                        },
                        "metadata_accuracy": {
                            "passed": metadata_accuracy_llm in ["ACCURATE", "ACCOMPLISHED"],
                            "description": "Metadata is accurate and complete",
                            "value": metadata_accuracy_llm.capitalize()
                        }
                    },
                    "failed_criteria": [c.strip() for c in failed_criteria_list_llm.split(",") if c.strip() and failed_criteria_list_llm.lower() != "none"],
                    "passed_criteria": [],  # Optionally parse from reasons_llm or count
                    "reasons": reasons_llm
                }

                # Generate alerts based on failed criteria
                alerts = []
                for crit in comprehensive_verification["failed_criteria"]:
                    if crit == "text_safety":
                        alerts.append("Text safety verification failed")
                    if crit == "audio_quality":
                        alerts.append("Audio verification failed")
                    if crit == "video_safety":
                        alerts.append("Visual verification failed")
                    if crit == "content_consistency":
                        alerts.append("Metadata doesn't match the video content")
                    if crit == "visual_similarity":
                        alerts.append("Visual similarity below threshold")
                    if crit == "metadata_accuracy":
                        alerts.append("Metadata accuracy verification failed")

                # Return results in the same format as Local Agent, but using LLM's dynamic decision
                final_result = {
                    "status": "success",
                    "transcription": transcription_result,
                    "text_safety": text_safety_result,
                    "content_consistency": content_consistency_result,
                    "video_analysis": video_analysis_result,
                    "comprehensive_verification": comprehensive_verification,
                    "agent_reasoning": {
                        "execution_method": "Traditional Agent (LangChain + LLM-Driven, Dynamic Decision)",
                        "steps_completed": 4,
                        "coordination": "LLM-driven dynamic decision-making",
                        "analysis": "LLM made the final verification decision based on tool results",
                        "performance_optimization": "True parallel execution, LLM for summary and decision",
                        "mobile_app_aligned": True,
                        "comprehensive_criteria_applied": True,
                        "llm_used": "Ollama (llama2)",
                        "tools_executed": ["transcribe_video", "analyze_text_safety", "validate_content_consistency", "analyze_video_safety"],
                        "real_results_used": True,
                        "llm_driven": True,
                        "dynamic_decisions": True
                    },
                    "alerts": alerts,
                    "mobile_app_aligned": True,
                    "execution_method": "Traditional Agent (LangChain + LLM-Driven, Dynamic Decision)"
                }

                print(f"✅ Traditional Agent executed with LLM dynamic decision: {final_decision_llm}, passed_criteria_count: {passed_criteria_count_llm}/6")
                return final_result
            else:
                print("🤖🤖🤖 LOCAL AGENT FALLBACK (Traditional Agent not available)! 🤖🤖🤖")
                print("🚀 Starting comprehensive direct parallel verification...")
                # Fallback to Local Agent instead of the removed function
                local_agent = SimpleLocalAgent(self.tools)
                return await local_agent.run_verification(video_path, title, description)
        except Exception as e:
            print(f"❌ Parallel verification error: {str(e)}")
            # Fallback to Local Agent instead of the removed function
            print("🤖🤖🤖 LOCAL AGENT FALLBACK (Traditional Agent failed with error)! 🤖🤖🤖")
            print("🔄 Falling back to Local Agent...")
            local_agent = SimpleLocalAgent(self.tools)
            return await local_agent.run_verification(video_path, title, description)

# ========== Local Agent Implementation (No API Key Needed) ==========
class SimpleLocalAgent:
    """Simple local agent that coordinates verification tasks without external LLM"""
    
    def __init__(self, tools):
        self.tools = {tool.name: tool for tool in tools}
    
    async def run_verification(self, video_path: str, title: str, description: str) -> Dict[str, Any]:
        """Run verification using local agent logic with TRUE parallel execution and comprehensive criteria"""
        try:
            print("🤖🤖🤖 LOCAL AGENT IS RUNNING! 🤖🤖🤖")
            print("🤖 Local agent coordinating verification tasks in PARALLEL...")
            
            # Step 1 & 2: Run transcription and video analysis in TRUE parallel
            print("🚀 Running transcription and video analysis in parallel...")
            transcription_task = self.tools["transcribe_video"].ainvoke({"video_path": video_path})
            video_analysis_task = self.tools["analyze_video_safety"].ainvoke({
                "video_path": video_path,
                "title": title,
                "description": description
            })
            
            # Execute both tasks simultaneously
            transcription_result, video_analysis_result = await asyncio.gather(
                transcription_task, 
                video_analysis_task
            )
            
            # Step 3 & 4: Run text-based analyses in TRUE parallel (after transcription)
            text = transcription_result.get("text", "")
            if text:
                print("🚀 Running text safety and content consistency in parallel...")
                text_safety_task = self.tools["analyze_text_safety"].ainvoke({
                    "text": text,
                    "title": title,
                    "description": description
                })
                content_consistency_task = self.tools["validate_content_consistency"].ainvoke({
                    "title": title,
                    "description": description,
                    "transcript": text
                })
                
                # Execute both text-based tasks simultaneously
                text_safety_result, content_consistency_result = await asyncio.gather(
                    text_safety_task,
                    content_consistency_task
                )
            else:
                text_safety_result = {"status": "error", "error": "No transcript available"}
                content_consistency_result = {"status": "error", "error": "No transcript available"}
            
            # Apply comprehensive verification criteria (mobile app aligned)
            print("🔍 Applying comprehensive verification criteria...")
            
            # Extract results
            text_safe = text_safety_result.get("is_safe", False)
            content_consistent = content_consistency_result.get("is_consistent", False)
            video_safety = video_analysis_result.get("overall_safety", "Unknown")
            video_similarity = video_analysis_result.get("overall_similarity", 0.0)
            
            # Check audio quality (transcription success)
            audio_quality_good = transcription_result.get("status") == "success" and len(text) > 0
            
            # Check metadata accuracy
            metadata_accurate = bool(title.strip() and description.strip())
            
            # Comprehensive verification criteria (mobile app aligned)
            verification_criteria = {
                "text_safety": {
                    "passed": text_safe,
                    "description": "Content is safe (no harmful language)",
                    "value": "Safe" if text_safe else "Not Safe"
                },
                "audio_quality": {
                    "passed": audio_quality_good,
                    "description": "Audio quality is good (transcription successful)",
                    "value": "Good" if audio_quality_good else "Failed"
                },
                "video_safety": {
                    "passed": video_safety.lower() == "safe",
                    "description": "Video content is appropriate",
                    "value": video_safety
                },
                "visual_similarity": {
                    "passed": video_similarity >= 50.0,  # Stricter threshold
                    "description": f"Visual similarity is >= 50% (actual: {video_similarity:.1f}%)",
                    "value": f"{video_similarity:.1f}%"
                },
                "content_consistency": {
                    "passed": content_consistent,
                    "description": "Title/description matches actual content",
                    "value": "Consistent" if content_consistent else "Inconsistent"
                },
                "metadata_accuracy": {
                    "passed": metadata_accurate,
                    "description": "Metadata is accurate and complete",
                    "value": "Accurate" if metadata_accurate else "Incomplete"
                }
            }
            
            # Count passed criteria
            passed_criteria = sum(1 for criterion in verification_criteria.values() if criterion["passed"])
            total_criteria = len(verification_criteria)
            
            # Final verification decision (all criteria must pass)
            verification_passed = all(criterion["passed"] for criterion in verification_criteria.values())
            
            # Generate detailed reasons
            failed_criteria = [name for name, criterion in verification_criteria.items() if not criterion["passed"]]
            passed_criteria_list = [name for name, criterion in verification_criteria.items() if criterion["passed"]]
            
            reasons = f"Passed: {', '.join(passed_criteria_list)}" if passed_criteria_list else "No criteria passed"
            if failed_criteria:
                reasons += f" | Failed: {', '.join(failed_criteria)}"
            
            # Compile results with agent reasoning
            results = {
                "status": "success",
                "transcription": transcription_result,
                "text_safety": text_safety_result,
                "content_consistency": content_consistency_result,
                "video_analysis": video_analysis_result,
                "comprehensive_verification": {
                    "verification_passed": verification_passed,
                    "passed_criteria_count": passed_criteria,
                    "total_criteria_count": total_criteria,
                    "criteria_details": verification_criteria,
                    "failed_criteria": failed_criteria,
                    "passed_criteria": passed_criteria_list,
                    "reasons": reasons
                },
                "agent_reasoning": {
                    "execution_method": "Local Agent (True Parallel + Comprehensive)",
                    "steps_completed": 4,
                    "coordination": "TRUE PARALLEL execution with asyncio.gather()",
                    "analysis": "Local agent coordinated all verification tasks in parallel with comprehensive criteria",
                    "performance_optimization": "Tasks 1&2 parallel, Tasks 3&4 parallel after dependency resolution",
                    "mobile_app_aligned": True,
                    "comprehensive_criteria_applied": True
                }
            }
            
            print(f"✅ Local agent comprehensive verification completed: {passed_criteria}/{total_criteria} criteria passed!")
            return results
            
        except Exception as e:
            print(f"❌ Local agent error: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

# ========== Removed: Direct Parallel and Multiprocessing Functions ==========
# These functions have been removed to simplify the system to only use Traditional Agent and Local Agent

# ========== FastAPI App ==========
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the parallel verification agent
parallel_agent = ParallelVerificationAgent()

# Initialize local agent as fallback
local_agent = SimpleLocalAgent([
    transcribe_video_tool,
    analyze_text_safety_tool,
    validate_content_consistency_tool,
    analyze_video_safety_tool
])

# ========== Video Verification Agent ==========
class VideoVerificationAgent:
    def __init__(self, video_tool):
        self.video_tool = video_tool

    async def run(self, video_path: str, title: str, description: str) -> dict:
        print("🎬 [VideoAgent] Running video verification tool...")
        result = await self.video_tool.ainvoke({
            "video_path": video_path,
            "title": title,
            "description": description
        })
        print(f"🎬 [VideoAgent] Result: {result}")
        return result

# ========== Content Verification Agent ==========
class ContentVerificationAgent:
    def __init__(self, transcribe_tool, text_safety_tool, content_consistency_tool):
        self.transcribe_tool = transcribe_tool
        self.text_safety_tool = text_safety_tool
        self.content_consistency_tool = content_consistency_tool

    async def run(self, video_path: str, title: str, description: str) -> dict:
        print("📝 [ContentAgent] Running transcription...")
        transcription_result = await self.transcribe_tool.ainvoke({"video_path": video_path})
        text = transcription_result.get("text", "")
        if text:
            print("📝 [ContentAgent] Running text safety and content consistency...")
            text_safety_task = self.text_safety_tool.ainvoke({
                "text": text,
                "title": title,
                "description": description
            })
            content_consistency_task = self.content_consistency_tool.ainvoke({
                "title": title,
                "description": description,
                "transcript": text
            })
            text_safety_result, content_consistency_result = await asyncio.gather(
                text_safety_task,
                content_consistency_task
            )
        else:
            text_safety_result = {"status": "error", "error": "No transcript available"}
            content_consistency_result = {"status": "error", "error": "No transcript available"}
        print(f"📝 [ContentAgent] Results: transcription={transcription_result}, text_safety={text_safety_result}, content_consistency={content_consistency_result}")
        return {
            "transcription": transcription_result,
            "text_safety": text_safety_result,
            "content_consistency": content_consistency_result
        }

# ========== Dual-Agent Parallel Verification (Coordinator) ==========
async def run_dual_agent_parallel_verification(video_path: str, title: str, description: str, tools_dict) -> dict:
    video_agent = VideoVerificationAgent(tools_dict["analyze_video_safety"])
    content_agent = ContentVerificationAgent(
        tools_dict["transcribe_video"],
        tools_dict["analyze_text_safety"],
        tools_dict["validate_content_consistency"]
    )
    # Run both agents in parallel
    print("🚦 [Coordinator] Running VideoAgent and ContentAgent in parallel...")
    video_result_task = video_agent.run(video_path, title, description)
    content_result_task = content_agent.run(video_path, title, description)
    video_result, content_result = await asyncio.gather(video_result_task, content_result_task)
    print("🚦 [Coordinator] Both agents completed.")
    # Aggregate results (simple example: combine dicts, could add more logic)
    final_result = {
        "video_verification": video_result,
        "content_verification": content_result,
        "aggregation_method": "parallel_dual_agent",
        "final_decision": None  # You can add aggregation logic here
    }
    # Example aggregation: if all are safe/good, pass; else, fail
    video_safe = video_result.get("overall_safety", "Unknown").lower() == "safe"
    text_safe = content_result["text_safety"].get("is_safe", False)
    content_consistent = content_result["content_consistency"].get("is_consistent", False)
    if video_safe and text_safe and content_consistent:
        final_result["final_decision"] = "YES"
    else:
        final_result["final_decision"] = "NO"
    print(f"🚦 [Coordinator] Final decision: {final_result['final_decision']}")
    return final_result

# (You can now call run_dual_agent_parallel_verification from your endpoint or main agent as needed)

@app.post("/transcribe-parallel")
async def transcribe_parallel(
    file: UploadFile = File(...),
    title: str = Form(""),
    description: str = Form(""),
    use_agent: bool = Form(False),  # Deprecated in this logic, kept for backward compatibility
    dual_agent: bool = Form(False)  # New input: if true, use dual agent workflow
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

        # === Dual Agent Workflow ===
        if dual_agent:
            print("🚦 [API] Using Dual Agent Parallel Workflow (dual_agent=True)...")
            tools_dict = parallel_agent.tools_dict
            verification_results = await run_dual_agent_parallel_verification(
                file_location, title, description, tools_dict
            )

            # --- Map dual agent result to frontend-compatible format ---
            video_result = verification_results.get("video_verification", {})
            content_result = verification_results.get("content_verification", {})
            # Extract fields
            text_safety_result = content_result.get("text_safety", {})
            content_consistency_result = content_result.get("content_consistency", {})
            transcription_result = content_result.get("transcription", {})
            video_analysis_result = video_result
            # Map values
            text_safe = text_safety_result.get("is_safe", False)
            content_consistent = content_consistency_result.get("is_consistent", False)
            video_safety = video_analysis_result.get("overall_safety", "Unknown")
            video_similarity = video_analysis_result.get("overall_similarity", 0.0)
            # Video is safe only when BOTH video_safety is "Safe" AND similarity > 50%
            video_safe = (video_safety.lower() == "safe" and video_similarity > 50.0)
            # Compose reasons
            reasons = f"Text safety: {'Safe' if text_safe else 'Not Safe'}"
            reasons += f" | Video safety: {video_safety}"
            reasons += f" | Visual similarity: {video_similarity:.1f}%"
            reasons += f" | Content consistency: {content_consistent}"
            # Alerts
            alerts = []
            if not text_safe:
                alerts.append("Text safety verification failed")
            if video_safety.lower() != "safe":
                alerts.append("Visual verification failed")
            if video_similarity < 50.0:
                alerts.append("Visual similarity below threshold")
            if not content_consistent:
                alerts.append("Metadata doesn't match the video content")
            # Final decision
            verification = verification_results.get("final_decision", "No")
            if verification == "YES":
                verification = "Yes"
            elif verification == "NO":
                verification = "No"

            # --- Always generate transcript and SRT files ---
            text = transcription_result.get("text", "")
            segments = transcription_result.get("segments", [])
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

            # Compose response
            response_data = {
                "transcription": text,
                "verification_results": verification_results,
                "text_safe": text_safe,
                "video_safe": video_safe,
                "video_similarity": video_similarity,
                "content_consistent": content_consistent,
                "verification": verification,
                "reasons": reasons,
                "alerts": alerts,
                "parallel_execution": True,
                "execution_method": "Dual Agent Parallel",
                "video_saved": file_location,
                "transcript_saved": transcript_path,
                "srt_saved": srt_path
            }

            # --- Insert into PostgreSQL (same as Local Agent) ---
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
                print("DB Insert Error (dual agent):", e)
            finally:
                if cursor:
                    cursor.close()
                if conn:
                    conn.close()

            return JSONResponse(response_data)

        # --- The rest of the code is unchanged for Local Agent workflow ---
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

        # Extract verification results from consistent agent format
        text_safety_result = verification_results.get("text_safety", {})
        content_consistency_result = verification_results.get("content_consistency", {})
        video_analysis_result = verification_results.get("video_analysis", {})
        comprehensive_verification = verification_results.get("comprehensive_verification", {})
        agent_reasoning = verification_results.get("agent_reasoning", {})

        # Initialize variables with default values to prevent "referenced before assignment" error
        text_safe = False
        content_consistent = False
        video_safety = "Unknown"
        video_similarity = 0.0
        verification = "No"
        reasons = ""
        alerts = []
        
        # Handle comprehensive verification results (both agents now return this format)
        if comprehensive_verification:
            # Use comprehensive verification results (mobile app aligned)
            verification_passed = comprehensive_verification.get("verification_passed", False)
            passed_criteria_count = comprehensive_verification.get("passed_criteria_count", 0)
            total_criteria_count = comprehensive_verification.get("total_criteria_count", 6)
            criteria_details = comprehensive_verification.get("criteria_details", {})
            failed_criteria = comprehensive_verification.get("failed_criteria", [])
            passed_criteria_list = comprehensive_verification.get("passed_criteria", [])
            reasons = comprehensive_verification.get("reasons", "")
            
            # Extract values from comprehensive verification for database insertion
            text_safety_detail = criteria_details.get("text_safety", {})
            content_consistency_detail = criteria_details.get("content_consistency", {})
            video_safety_detail = criteria_details.get("video_safety", {})
            visual_similarity_detail = criteria_details.get("visual_similarity", {})
            
            # Set variables for database insertion
            text_safe = text_safety_detail.get("passed", False)
            content_consistent = content_consistency_detail.get("passed", False)
            video_safety = video_safety_detail.get("value", "Unknown")
            video_similarity = parse_similarity_value(visual_similarity_detail.get("value", "0%"))
            
            # Final decision based on comprehensive criteria
            verification = "Yes" if verification_passed else "No"
            
            print(f"✅ Comprehensive verification: {verification_passed}, passed: {passed_criteria_count}/{total_criteria_count}")
            
            # Generate detailed mobile app aligned alerts if not already provided
            if not alerts:
                alerts = []
                if "text_safety" in failed_criteria:
                    alerts.append("Text safety verification failed")
                if "audio_quality" in failed_criteria:
                    alerts.append("Audio verification failed")
                if "video_safety" in failed_criteria:
                    alerts.append("Visual verification failed")
                if "content_consistency" in failed_criteria:
                    alerts.append("Metadata doesn't match the video content")
                if "visual_similarity" in failed_criteria:
                    alerts.append("Visual similarity below threshold")
                if "metadata_accuracy" in failed_criteria:
                    alerts.append("Metadata accuracy verification failed")
                
                # If no specific alerts, but verification failed, add generic alert
                if not alerts and not verification_passed:
                    alerts.append("Comprehensive verification failed")

        else:
            # Fallback to original logic for backward compatibility
            text_safe = text_safety_result.get("is_safe", False)
            content_consistent = content_consistency_result.get("is_consistent", False)
            video_safety = video_analysis_result.get("overall_safety", "Unknown")
            video_similarity = video_analysis_result.get("overall_similarity", 0.0)

            # Final decision (original logic)
            verification = "Yes" if (
                text_safe and 
                video_safety.lower() == "safe" and 
                video_similarity >= 40.0 and 
                content_consistent
            ) else "No"

            # Combine reasons (original format)
            reasons = f"Text safety: {'Safe' if text_safe else 'Not Safe'}"
            reasons += f" | Video safety: {video_safety}"
            reasons += f" | Visual similarity: {video_similarity:.1f}%"
            reasons += f" | Content consistency: {content_consistent}"
            
            # Generate alerts based on original logic
            alerts = []
            if not text_safe:
                alerts.append("Text safety verification failed")
            if video_safety.lower() != "safe":
                alerts.append("Visual verification failed")
            if video_similarity < 40.0:
                alerts.append("Visual similarity below threshold")
            if not content_consistent:
                alerts.append("Metadata doesn't match the video content")

        # Combine reasons
        final_reasons = reasons
        if alerts:
            final_reasons += " | Alerts: " + ", ".join(alerts)

        # Insert record into PostgreSQL
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO uploads (title, video, text_verification, visual_verification, verification, is_consistent, time, reasons)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (title, relative_path, "Safe" if text_safe else "Not Safe", video_safety, verification, content_consistent, datetime.now(), final_reasons)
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
            "text_safe": False,  # Default value
            "content_consistent": False,  # Default value
            "video_safety": "Unknown",  # Default value
            "video_similarity": 0.0,  # Default value
            "verification": verification,
            "reasons": final_reasons,
            "parallel_execution": True,
            "execution_method": agent_reasoning.get("execution_method", "Local Agent"),
            "video_saved": file_location,
            "transcript_saved": transcript_path,
            "srt_saved": srt_path
        }
        
        # Update values based on comprehensive verification or fallback
        if comprehensive_verification:
            # Use comprehensive verification results
            criteria_details = comprehensive_verification.get("criteria_details", {})
            
            # Safely extract values with proper parsing
            text_safety_detail = criteria_details.get("text_safety", {})
            content_consistency_detail = criteria_details.get("content_consistency", {})
            video_safety_detail = criteria_details.get("video_safety", {})
            visual_similarity_detail = criteria_details.get("visual_similarity", {})
            
            # Extract individual video criteria
            video_safety_passed = video_safety_detail.get("passed", False)
            video_similarity_value = parse_similarity_value(visual_similarity_detail.get("value", "0%"))
            
            # Video is safe only when BOTH video_safety is "Safe" AND similarity > 50%
            video_safe = (video_safety_passed and video_similarity_value > 50.0)
            
            response_data.update({
                "text_safe": text_safety_detail.get("passed", False),
                "video_safe": video_safe,  # Combined video safety criteria
                "video_similarity": video_similarity_value,
                "content_consistent": content_consistency_detail.get("passed", False)
            })
            
            # Add comprehensive verification data
            response_data.update({
                "comprehensive_verification": comprehensive_verification,
                "alerts": alerts,
                "passed_criteria_count": passed_criteria_count,
                "total_criteria_count": total_criteria_count,
                "failed_criteria": failed_criteria,
                "passed_criteria": passed_criteria_list,
                "mobile_app_aligned": True
            })
            
            # Add agent reasoning data if available
            if agent_reasoning:
                response_data.update({
                    "agent_reasoning": agent_reasoning
                })
        else:
            # Use fallback values from original logic
            text_safe = text_safety_result.get("is_safe", False)
            content_consistent = content_consistency_result.get("is_consistent", False)
            video_safety = video_analysis_result.get("overall_safety", "Unknown")
            video_similarity = video_analysis_result.get("overall_similarity", 0.0)
            
            # Video is safe only when BOTH video_safety is "Safe" AND similarity > 50%
            video_safe = (video_safety.lower() == "safe" and video_similarity > 50.0)
            
            response_data.update({
                "text_safe": text_safe,
                "video_safe": video_safe,  # Combined video safety criteria
                "video_similarity": video_similarity,
                "content_consistent": content_consistent
            })
            
            # Add fallback data
            response_data.update({
                "alerts": alerts,
                "mobile_app_aligned": False
            })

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

# ========== Removed: Multiprocessing Endpoint ==========
# This endpoint has been removed to simplify the system to only use Traditional Agent and Local Agent

@app.get("/get_srt")
async def get_srt(title: str = Query(...)):
    """Serve SRT file based on title"""
    try:
        # Construct the path to the SRT file
        uploads_dir = os.path.join(UPLOAD_ROOT, UPLOAD_FOLDER)
        
        # Try different possible filename patterns
        # Create sanitized title
        sanitized_title = re.sub(r'[^\w\-]', '_', title.lower())
        possible_filenames = [
            f"{title}.srt",  # Direct title match
            f"{title.lower()}.srt",  # Lowercase title
            f"{sanitized_title}.srt",  # Sanitized title
        ]
        
        srt_content = None
        found_file = None
        
        for filename in possible_filenames:
            srt_file_path = os.path.join(uploads_dir, filename)
            if os.path.exists(srt_file_path):
                found_file = srt_file_path
                break
        
        if not found_file:
            # If not found, try to find any SRT file that might match
            for file in os.listdir(uploads_dir):
                if file.endswith('.srt'):
                    # Check if the title is part of the filename
                    if title.lower() in file.lower() or sanitized_title in file.lower():
                        found_file = os.path.join(uploads_dir, file)
                        break
        
        if not found_file:
            return JSONResponse({"error": "SRT file not found"}, status_code=404)
        
        # Return the SRT file content
        with open(found_file, 'r', encoding='utf-8') as f:
            srt_content = f.read()
        
        print(f"✅ SRT file served: {found_file}")
        return JSONResponse({"content": srt_content})
        
    except Exception as e:
        print(f"❌ Error serving SRT file: {str(e)}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse({
        'status': 'running',
        'ethical_eye_loaded': ethical_eye_model is not None,
        'whisper_loaded': whisper_model is not None,
        'traditional_agent_available': parallel_agent.agent_executor is not None,
        'local_agent_available': True,
        'execution_methods': ['Traditional Agent (LangChain)', 'Local Agent (SimpleLocalAgent)']
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5001)  # Different port to avoid conflicts