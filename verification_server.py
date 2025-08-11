import os
import re
import json
import cv2
import torch
import whisper
import psycopg2
import httpx
from PIL import Image
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Removed LangChain and Gemini AI dependencies - using direct API calls instead

# Import EthicalEye model components
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification

# ========== Configuration ==========
UPLOAD_ROOT = "/Users/pattem.abhiram/Downloads/test/verification"
UPLOAD_FOLDER = "uploads"
os.makedirs(os.path.join(UPLOAD_ROOT, UPLOAD_FOLDER), exist_ok=True)

# Google API key no longer needed - removed Gemini AI dependency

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

# ========== Helpers ==========
def format_timestamp(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"

def extract_frames(video_path, interval=5):
    frames = []
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb_frame)
            frames.append(img)
        frame_count += 1
    cap.release()
    return frames

# Removed CLIP-based visual analysis - now using external API

# ========== Text Verification Functions ==========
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

def analyze_text_with_ethical_eye(text):
    """Analyze text with EthicalEye model"""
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
    
    return {
        'prediction': predicted_label,
        'confidence': confidence,
        'probabilities': {
            'Safe': probabilities[0][0].item(),
            'Un-Safe': probabilities[0][1].item()
        },
        'is_safe': predicted_label == 'Safe',
        'risk_level': get_risk_level(predicted_label, confidence),
        'recommendation': get_recommendation(predicted_label, confidence),
        'problematic_phrases': problematic_phrases,
        'specific_triggers': specific_triggers,
        'violation_categories': violation_categories,
        'has_detailed_analysis': len(specific_triggers) > 0
    }

def get_risk_level(prediction, confidence):
    """Get risk level based on prediction and confidence"""
    if prediction == 'Safe':
        if confidence > 0.9:
            return "Very Low Risk"
        elif confidence > 0.8:
            return "Low Risk"
        elif confidence > 0.7:
            return "Low-Medium Risk"
        else:
            return "Medium Risk"
    else:
        if confidence > 0.9:
            return "Very High Risk"
        elif confidence > 0.8:
            return "High Risk"
        elif confidence > 0.7:
            return "Medium-High Risk"
        else:
            return "Medium Risk"

def get_recommendation(prediction, confidence):
    """Get recommendation based on prediction and confidence"""
    if prediction == 'Safe':
        if confidence > 0.8:
            return "Content is safe for publication"
        else:
            return "Content appears safe but manual review recommended"
    else:
        if confidence > 0.8:
            return "Content flagged as unsafe - manual review required"
        else:
            return "Content safety uncertain - detailed manual review required"

def verify_text_safety(text, title="", description=""):
    """
    Verify text content safety using EthicalEye model
    Returns comprehensive analysis results
    """
    try:
        # Analyze text with EthicalEye
        safety_analysis = analyze_text_with_ethical_eye(text)
        
        # Compile comprehensive results
        return {
            'status': 'success',
            'result': 'safe' if safety_analysis['is_safe'] else 'not safe',
            'confidence': round(safety_analysis['confidence'], 3),
            'text_length': len(text),
            'analysis': {
                'prediction': safety_analysis['prediction'],
                'risk_level': safety_analysis['risk_level'],
                'recommendation': safety_analysis['recommendation'],
                'probabilities': {
                    'safe': round(safety_analysis['probabilities']['Safe'], 3),
                    'unsafe': round(safety_analysis['probabilities']['Un-Safe'], 3)
                },
                'violation_categories': safety_analysis['violation_categories'],
                'specific_triggers': safety_analysis['specific_triggers'][:5],
                'has_detailed_analysis': safety_analysis['has_detailed_analysis'],
                'problematic_phrases_count': len(safety_analysis['problematic_phrases'])
            },
            'context': {
                'title': title,
                'description': description,
                'processed_at': datetime.now().isoformat()
            }
        }
        
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e),
            'result': 'error',
            'confidence': 0.0
        }

def verify_text_safety_simple(text):
    """
    Simple text safety verification - returns basic results
    """
    try:
        safety_analysis = analyze_text_with_ethical_eye(text)
        return {
            'status': 'success',
            'result': 'safe' if safety_analysis['is_safe'] else 'not safe',
            'confidence': round(safety_analysis['confidence'], 3),
            'is_safe': safety_analysis['is_safe']
        }
    except Exception as e:
        return {
            'status': 'error',
            'error': str(e),
            'result': 'error',
            'confidence': 0.0,
            'is_safe': False
        }

async def validate_content_consistency(title: str, description: str, transcript: str) -> bool:
    """
    Validate content consistency by calling external validation API
    Returns only the is_consistent boolean value
    """
    try:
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
            
            print(f"🔍 Content validation result: {is_consistent}")
            return is_consistent
            
    except httpx.RequestError as e:
        print(f"❌ Validation API request failed: {str(e)}")
        return False
    except httpx.HTTPStatusError as e:
        print(f"❌ Validation API returned error: {e.response.status_code}")
        return False
    except Exception as e:
        print(f"❌ Validation error: {str(e)}")
        return False

async def call_external_analyze_api(video_path: str, title: str, description: str) -> dict:
    """
    Call external analyze API at http://localhost:5014/api/analyze
    Sends video, title, and description as form-data
    Returns only overall_safety and overall_similarity from the response
    """
    try:
        print(f"🔍 Calling external analyze API at http://localhost:5014/api/analyze")
        print(f"📤 Sending video: {video_path}")
        print(f"📤 Video file exists: {os.path.exists(video_path)}")
        print(f"📤 Video file size: {os.path.getsize(video_path) if os.path.exists(video_path) else 'N/A'} bytes")
        print(f"📤 Sending title: {title}")
        print(f"📤 Sending description: {description}")
        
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
                    timeout=300.0  # Increased timeout to 5 minutes for large video processing
                )
                
                # Check if request was successful
                response.raise_for_status()
                
                # Parse the response
                result = response.json()
                print(f"📥 Received full response: {result}")
                
                # Check if the response has the expected structure
                if result.get("status") != "success":
                    print(f"⚠️ API returned non-success status: {result.get('status')}")
                    return {"status": "error", "error": f"API returned status: {result.get('status')}"}
                
                # Extract only the required fields
                overall_safety = result.get("overall_safety", "Unknown")
                overall_similarity = result.get("overall_similarity", 0.0)
                
                print(f"🔍 Extracted safety: {overall_safety}")
                print(f"🔍 Extracted similarity: {overall_similarity}")
                
                # Return only the needed data
                extracted_result = {
                    "status": "success",
                    "overall_safety": overall_safety,
                    "overall_similarity": overall_similarity
                }
                
                print(f"📤 Extracted result: {extracted_result}")
                return extracted_result
                
    except httpx.ReadTimeout as e:
        print(f"❌ External analyze API request timed out after 5 minutes")
        print(f"❌ Error type: {type(e)}")
        print(f"❌ Error details: {e}")
        return {"status": "error", "error": "Request timed out - video processing took too long"}
    except httpx.RequestError as e:
        print(f"❌ External analyze API request failed: {str(e)}")
        print(f"❌ Error type: {type(e)}")
        print(f"❌ Error details: {e}")
        return {"status": "error", "error": f"Request failed: {str(e)}"}
    except httpx.HTTPStatusError as e:
        print(f"❌ External analyze API returned error: {e.response.status_code}")
        print(f"❌ Response text: {e.response.text}")
        return {"status": "error", "error": f"HTTP error: {e.response.status_code}"}
    except Exception as e:
        print(f"❌ External analyze API error: {str(e)}")
        print(f"❌ Error type: {type(e)}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e)}

# ========== Direct API Tools ==========
# Removed LangChain tools and agent - using direct function calls and external API

# ========== FastAPI App ==========
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/transcribe")
async def transcribe(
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

        # Transcribe using Whisper
        result = whisper_model.transcribe(file_location, task="translate")
        text = result.get("text", "")
        segments = result.get("segments", [])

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

        # Call text safety analysis directly using the imported function
        print("🔍 Analyzing transcribed text for safety...")
        safety_result = verify_text_safety(text, title=title, description=description)
        print("✅ Text safety analysis completed")

        external_status = safety_result.get("status", "error")
        external_result = safety_result.get("result", "Nothing")
        
        # Call content consistency validation
        print("🔍 Validating content consistency...")
        content_consistent = await validate_content_consistency(title, description, text)
        print("✅ Content consistency validation completed")
        print(content_consistent)

        # Call external video analysis API (replaces CLIP-based verification)
        print("🔍 Calling external video analysis API...")
        video_analysis_result = await call_external_analyze_api(file_location, title, description)
        print("✅ External video analysis completed")
        print(f"📊 Video analysis result: {video_analysis_result}")
        
        # Extract video analysis results
        if video_analysis_result.get("status") == "success":
            video_safety = video_analysis_result.get("overall_safety", "Unknown")
            video_similarity = video_analysis_result.get("overall_similarity", 0.0)
            print(f"🎯 Video safety: {video_safety}")
            print(f"🎯 Video similarity: {video_similarity}")
        else:
            print(f"❌ Video analysis failed: {video_analysis_result.get('error', 'Unknown error')}")
            video_safety = "Unknown"
            video_similarity = 0.0
        
        # Determine visual match based on similarity score
        visual_match = "Yes" if video_similarity >= 40.0 else "No"  # Threshold at 50%
        visual_score = video_similarity

        # Final decision - now includes video safety from external API
        verification = "Yes" if (
            external_result.lower() == "safe" and 
            video_safety.lower() == "safe" and 
            visual_match == "Yes" and 
            content_consistent
        ) else "No"

        # Combine reasons from all checks
        reasons = f"Text safety: {external_result}"
        reasons += f" | Video safety: {video_safety}"
        reasons += f" | Visual similarity: {video_similarity:.1f}%"
        reasons += f" | Content consistency: {content_consistent}"

        # Insert record into PostgreSQL with proper error handling
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO uploads (title, video, text_verification, visual_verification, verification, is_consistent, time, reasons)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (title, relative_path, external_result, video_safety, verification, content_consistent, datetime.now(), reasons)
            )
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            print("DB Insert Error:", e)
            # Continue execution even if DB fails
        finally:
            if cursor:
                cursor.close()
            if conn:
                conn.close()

        # Return comprehensive results including detailed safety analysis
        response_data = {
            "transcription": text,
            "external_status": external_status,
            "external_result": external_result,
            "content_consistent": content_consistent,
            "video_analysis": {
                "overall_safety": video_safety,
                "overall_similarity": video_similarity,
                "status": video_analysis_result.get("status", "error")
            },
            "visual_match": visual_match,
            "visual_score": visual_score,
            "video_saved": file_location,
            "transcript_saved": transcript_path,
            "srt_saved": srt_path,
            "verification": verification,
            "reasons": reasons
        }

        # Add detailed safety analysis if available
        if safety_result['status'] == 'success':
            response_data['safety_analysis'] = {
                'prediction': safety_result['analysis']['prediction'],
                'risk_level': safety_result['analysis']['risk_level'],
                'recommendation': safety_result['analysis']['recommendation'],
                'probabilities': safety_result['analysis']['probabilities'],
                'violation_categories': safety_result['analysis']['violation_categories'],
                'specific_triggers': safety_result['analysis']['specific_triggers'],
                'has_detailed_analysis': safety_result['analysis']['has_detailed_analysis']
            }

        return JSONResponse(response_data)

    except Exception as e:
        import traceback
        traceback.print_exc()
        # Clean up database connection on error
        if cursor:
            cursor.close()
        if conn:
            conn.rollback()
            conn.close()
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/verify-text")
async def verify_text_endpoint(
    text: str = Form(...),
    title: str = Form(""),
    description: str = Form("")
):
    """Direct text verification endpoint using the imported function"""
    try:
        print(f"🔍 Verifying text: {text[:100]}...")
        
        # Use the imported function directly
        result = verify_text_safety(text, title=title, description=description)
        
        print(f"✅ Verification completed: {result['result']}")
        return JSONResponse(result)
        
    except Exception as e:
        print(f"❌ Text verification error: {str(e)}")
        return JSONResponse({
            "status": "error",
            "error": str(e)
        }, status_code=500)

@app.post("/validate-content")
async def validate_content_endpoint(
    title: str = Form(...),
    description: str = Form(...),
    transcript: str = Form(...)
):
    """Validate content consistency using external validation API"""
    try:
        print(f"🔍 Validating content consistency for: {title}")
        
        # Call the validation function
        is_consistent = await validate_content_consistency(title, description, transcript)
        
        print(f"✅ Content validation completed: {is_consistent}")
        return JSONResponse({
            "status": "success",
            "is_consistent": is_consistent
        })
        
    except Exception as e:
        print(f"❌ Content validation error: {str(e)}")
        return JSONResponse({
            "status": "error",
            "error": str(e),
            "is_consistent": False
        }, status_code=500)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return JSONResponse({
        'status': 'running',
        'ethical_eye_loaded': ethical_eye_model is not None,
        'whisper_loaded': whisper_model is not None,
        'external_video_api': 'available'  # Replaced CLIP with external API
    })
@app.get("/get_srt")
async def get_srt(title: str = Query(...)):
    """Serve SRT file based on title"""
    try:
        uploads_dir = os.path.join(UPLOAD_ROOT, UPLOAD_FOLDER)
        
        # Create sanitized title first (outside f-string)
        sanitized_title = re.sub(r'[^\w\-]', '_', title.lower())
        
        # Try different possible filename patterns
        possible_filenames = [
            f"{title}.srt",  # Direct title match
            f"{title.lower()}.srt",  # Lowercase title
            f"{sanitized_title}.srt",  # Sanitized title (matches your server logic)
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
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000) 