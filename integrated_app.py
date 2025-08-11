#!/usr/bin/env python3
"""
Integrated Whisper + EthicalEye Web Application
=============================================

This application provides a unified interface for:
1. Video upload and metadata input
2. Whisper transcript extraction
3. EthicalEye content safety analysis
4. Combined results display

Usage: python3 integrated_app.py
Access: http://localhost:5000
"""

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
import os
import sys
import json
import tempfile
import time
from datetime import datetime
from pathlib import Path
import torch
from transformers import XLMRobertaTokenizer, XLMRobertaForSequenceClassification

# Add Whisper model path to system path
whisper_model_path = "./Whisper_Model"
sys.path.append(whisper_model_path)

# Import Whisper functionality
try:
    from whisper_extractor import WhisperTranscriptExtractor
    WHISPER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  Whisper import failed: {e}")
    WHISPER_AVAILABLE = False

app = Flask(__name__)
CORS(app)

# Global variables for models
ethical_eye_tokenizer = None
ethical_eye_model = None
whisper_extractor = None

# Configuration
UPLOAD_FOLDER = 'uploads'
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB
ALLOWED_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v'}

# Ensure upload directory exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
    global whisper_extractor
    
    if not WHISPER_AVAILABLE:
        print("❌ Whisper not available")
        return False
    
    try:
        print("🎵 Loading Whisper model...")
        whisper_extractor = WhisperTranscriptExtractor(model_size="base")
        if whisper_extractor.load_model():
            print("✅ Whisper model loaded successfully!")
            return True
        return False
        
    except Exception as e:
        print(f"❌ Error loading Whisper model: {str(e)}")
        return False

def find_problematic_phrases(text):
    """Find specific problematic phrases that trigger safety concerns"""
    import re
    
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

def allowed_file(filename):
    """Check if file extension is allowed"""
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS

# HTML Template for the integrated interface
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Video Content Safety Analyzer - Whisper + EthicalEye</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 300;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .content {
            padding: 40px;
        }
        
        .form-section {
            margin-bottom: 30px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        .form-group label {
            display: block;
            font-weight: 600;
            margin-bottom: 8px;
            color: #333;
        }
        
        .form-group input, .form-group textarea {
            width: 100%;
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 16px;
            transition: border-color 0.3s ease;
        }
        
        .form-group input:focus, .form-group textarea:focus {
            outline: none;
            border-color: #4CAF50;
            box-shadow: 0 0 0 3px rgba(76, 175, 80, 0.1);
        }
        
        .file-upload {
            position: relative;
            display: inline-block;
            cursor: pointer;
            width: 100%;
        }
        
        .file-upload input[type=file] {
            position: absolute;
            left: -9999px;
        }
        
        .file-upload-label {
            display: block;
            padding: 20px;
            border: 2px dashed #4CAF50;
            border-radius: 8px;
            text-align: center;
            background: #f8f9fa;
            transition: all 0.3s ease;
        }
        
        .file-upload-label:hover {
            background: #e8f5e8;
            border-color: #45a049;
        }
        
        .analyze-btn {
            background: linear-gradient(135deg, #4CAF50 0%, #45a049 100%);
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.2em;
            border-radius: 50px;
            cursor: pointer;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(76, 175, 80, 0.3);
            width: 100%;
        }
        
        .analyze-btn:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(76, 175, 80, 0.4);
        }
        
        .analyze-btn:disabled {
            background: #ccc;
            cursor: not-allowed;
            transform: none;
            box-shadow: none;
        }
        
        .results-section {
            margin-top: 30px;
            padding: 20px;
            background: #f8f9fa;
            border-radius: 15px;
            display: none;
        }
        
        .results-section.show {
            display: block;
            animation: slideIn 0.5s ease;
        }
        
        @keyframes slideIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .result-card {
            background: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }
        
        .result-card h3 {
            margin-bottom: 15px;
            color: #333;
            border-bottom: 2px solid #4CAF50;
            padding-bottom: 10px;
        }
        
        .safety-result {
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
        }
        
        .safety-safe {
            background: linear-gradient(135deg, #e8f5e8 0%, #f0f8f0 100%);
            border-left: 4px solid #4CAF50;
        }
        
        .safety-unsafe {
            background: linear-gradient(135deg, #ffeaea 0%, #fff0f0 100%);
            border-left: 4px solid #f44336;
        }
        
        .progress-bar {
            width: 100%;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }
        
        .progress-fill {
            height: 100%;
            transition: width 0.8s ease;
        }
        
        .progress-safe { background: linear-gradient(90deg, #4CAF50, #66BB6A); }
        .progress-unsafe { background: linear-gradient(90deg, #f44336, #ef5350); }
        
        .loading {
            text-align: center;
            padding: 40px;
            color: #666;
        }
        
        .loading-spinner {
            border: 4px solid #f3f3f3;
            border-top: 4px solid #4CAF50;
            border-radius: 50%;
            width: 40px;
            height: 40px;
            animation: spin 1s linear infinite;
            margin: 0 auto 20px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        .transcript-text {
            background: #f8f9fa;
            padding: 15px;
            border-radius: 8px;
            border-left: 4px solid #2196F3;
            max-height: 200px;
            overflow-y: auto;
            font-family: monospace;
            line-height: 1.5;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin: 15px 0;
        }
        
        .stat-item {
            text-align: center;
            padding: 15px;
            background: rgba(255,255,255,0.7);
            border-radius: 10px;
        }
        
        .stat-value {
            font-size: 1.5em;
            font-weight: 600;
            margin-bottom: 5px;
        }
        
        .stat-label {
            font-size: 0.9em;
            color: #666;
        }
        
        .trigger-section {
            margin-top: 20px;
            padding: 15px;
            background: rgba(255,255,255,0.9);
            border-radius: 8px;
            border-left: 4px solid #f44336;
        }
        
        .trigger-item {
            padding: 8px 12px;
            background: #ffebee;
            border-radius: 6px;
            border-left: 3px solid #f44336;
            margin-bottom: 8px;
        }
        
        .trigger-text {
            font-weight: 600;
            color: #c62828;
            margin-bottom: 2px;
        }
        
        .trigger-description {
            font-size: 0.85em;
            color: #666;
        }
        
        .explanation-box {
            margin-top: 15px;
            padding: 10px;
            background: #fff3e0;
            border-radius: 6px;
            font-size: 0.9em;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎬 Video Content Safety Analyzer</h1>
            <p>Upload a video for transcript extraction and content safety analysis</p>
        </div>
        
        <div class="content">
            <form id="uploadForm" enctype="multipart/form-data">
                <div class="form-section">
                    <div class="form-group">
                        <label for="videoFile">Video File</label>
                        <div class="file-upload">
                            <input type="file" id="videoFile" name="video" accept=".mp4,.avi,.mov,.mkv,.wmv,.flv,.webm,.m4v" required>
                            <label for="videoFile" class="file-upload-label">
                                <div>📁 Click to select video file</div>
                                <div style="font-size: 0.9em; color: #666; margin-top: 5px;">
                                    Supported: MP4, AVI, MOV, MKV, WMV, FLV, WebM, M4V (Max: 500MB)
                                </div>
                            </label>
                        </div>
                        <div id="fileName" style="margin-top: 10px; font-size: 0.9em; color: #666;"></div>
                    </div>
                    
                    <div class="form-group">
                        <label for="title">Video Title</label>
                        <input type="text" id="title" name="title" placeholder="Enter a descriptive title for your video" required>
                    </div>
                    
                    <div class="form-group">
                        <label for="description">Video Description</label>
                        <textarea id="description" name="description" rows="3" 
                                placeholder="Provide a detailed description of what the video contains or teaches" required></textarea>
                    </div>
                    
                    <button type="submit" class="analyze-btn" id="analyzeBtn">
                        🔍 Analyze Video Content
                    </button>
                </div>
            </form>
            
            <div id="resultsSection" class="results-section">
                <div id="loadingContent" class="loading">
                    <div class="loading-spinner"></div>
                    <div id="loadingText">Processing your video...</div>
                    <div id="progressText" style="margin-top: 10px; font-size: 0.9em;"></div>
                </div>
                
                <div id="resultContent" style="display: none;">
                    <!-- Results will be populated here -->
                </div>
            </div>
        </div>
    </div>

    <script>
        const uploadForm = document.getElementById('uploadForm');
        const videoFile = document.getElementById('videoFile');
        const fileName = document.getElementById('fileName');
        const analyzeBtn = document.getElementById('analyzeBtn');
        const resultsSection = document.getElementById('resultsSection');
        const loadingContent = document.getElementById('loadingContent');
        const resultContent = document.getElementById('resultContent');
        const loadingText = document.getElementById('loadingText');
        const progressText = document.getElementById('progressText');

        // File selection handler
        videoFile.addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) {
                fileName.textContent = `Selected: ${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`;
            }
        });

        // Form submission
        uploadForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const formData = new FormData(uploadForm);
            
            // Show loading state
            analyzeBtn.disabled = true;
            analyzeBtn.textContent = '🔄 Processing...';
            resultsSection.className = 'results-section show';
            loadingContent.style.display = 'block';
            resultContent.style.display = 'none';
            
            loadingText.textContent = 'Uploading video and extracting transcript...';
            progressText.textContent = 'This may take a few minutes depending on video length';

            try {
                const response = await fetch('/analyze', {
                    method: 'POST',
                    body: formData
                });

                const data = await response.json();

                if (data.error) {
                    throw new Error(data.error);
                }

                // Hide loading, show results
                loadingContent.style.display = 'none';
                resultContent.style.display = 'block';
                displayResults(data);

            } catch (error) {
                console.error('Error:', error);
                loadingText.innerHTML = '❌ Error: ' + error.message;
                progressText.textContent = 'Please try again or contact support';
            } finally {
                analyzeBtn.disabled = false;
                analyzeBtn.textContent = '🔍 Analyze Video Content';
            }
        });

        function displayResults(data) {
            const transcript = data.transcript_data;
            const safety = data.safety_analysis;
            const metadata = data.video_metadata;
            
            resultContent.innerHTML = `
                <div class="result-card">
                    <h3>📹 Video Information</h3>
                    <div class="stats-grid">
                        <div class="stat-item">
                            <div class="stat-value">${metadata.file_name}</div>
                            <div class="stat-label">File Name</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${(metadata.file_size / 1024 / 1024).toFixed(1)} MB</div>
                            <div class="stat-label">File Size</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${transcript.language.toUpperCase()}</div>
                            <div class="stat-label">Detected Language</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-value">${data.processing_time_total.toFixed(1)}s</div>
                            <div class="stat-label">Processing Time</div>
                        </div>
                    </div>
                </div>
                
                <div class="result-card">
                    <h3>📝 Extracted Transcript</h3>
                    <p><strong>Length:</strong> ${transcript.character_count} characters</p>
                    <div class="transcript-text">${transcript.text}</div>
                </div>
                
                <div class="result-card">
                    <h3>🛡️ Content Safety Analysis</h3>
                    <div class="safety-result ${safety.is_safe ? 'safety-safe' : 'safety-unsafe'}">
                        <div style="display: flex; align-items: center; margin-bottom: 10px;">
                            <span style="font-size: 1.5em; margin-right: 10px;">
                                ${safety.is_safe ? '✅' : '⚠️'}
                            </span>
                            <span style="font-size: 1.2em; font-weight: 600;">
                                ${safety.prediction} Content
                            </span>
                        </div>
                        
                        <div class="progress-bar">
                            <div class="progress-fill ${safety.is_safe ? 'progress-safe' : 'progress-unsafe'}" 
                                 style="width: ${(safety.confidence * 100).toFixed(1)}%"></div>
                        </div>
                        
                        <div class="stats-grid" style="margin-top: 15px;">
                            <div class="stat-item">
                                <div class="stat-value">${(safety.confidence * 100).toFixed(1)}%</div>
                                <div class="stat-label">Confidence</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">${safety.risk_level}</div>
                                <div class="stat-label">Risk Level</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">${(safety.probabilities.Safe * 100).toFixed(1)}%</div>
                                <div class="stat-label">Safe Score</div>
                            </div>
                            <div class="stat-item">
                                <div class="stat-value">${(safety.probabilities['Un-Safe'] * 100).toFixed(1)}%</div>
                                <div class="stat-label">Unsafe Score</div>
                            </div>
                        </div>
                        
                        ${safety.has_detailed_analysis ? `
                        <div class="trigger-section">
                            <h4 style="margin: 0 0 10px 0; color: #d32f2f;">🎯 Specific Safety Triggers Detected</h4>
                            <div style="margin-bottom: 15px; padding: 8px 12px; background: #fff; border-radius: 6px; border: 1px solid #ffcdd2;">
                                <div style="font-weight: 600; color: #d32f2f; margin-bottom: 5px;">Violation Categories:</div>
                                <div style="font-size: 0.9em; color: #666;">
                                    ${safety.violation_categories.join(', ')}
                                </div>
                            </div>
                            <div style="font-size: 0.9em; margin-bottom: 15px; color: #666;">
                                The following phrases triggered safety concerns:
                            </div>
                            <div>
                                ${safety.specific_triggers.map(trigger => `
                                    <div class="trigger-item">
                                        <div class="trigger-text">"${trigger.text}"</div>
                                        <div class="trigger-description">
                                            ${trigger.category}: ${trigger.description}
                                        </div>
                                    </div>
                                `).join('')}
                            </div>
                            <div class="explanation-box">
                                <strong style="color: #f57c00;">💡 Why this was flagged:</strong><br>
                                EthicalEye detected multiple problematic language patterns that could be harmful to audiences or violate content safety guidelines.
                            </div>
                        </div>
                        ` : ''}
                        
                        <div style="margin-top: 15px; padding: 10px; background: rgba(255,255,255,0.8); border-radius: 8px;">
                            <strong>Recommendation:</strong> ${safety.recommendation}
                        </div>
                    </div>
                </div>
            `;
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/analyze', methods=['POST'])
def analyze_video():
    """Process video through Whisper and EthicalEye"""
    try:
        start_time = time.time()
        
        # Check if models are loaded
        if not ethical_eye_tokenizer or not ethical_eye_model:
            return jsonify({'error': 'EthicalEye model not loaded'}), 500
        
        if not whisper_extractor:
            return jsonify({'error': 'Whisper model not loaded'}), 500
        
        # Get form data
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        
        if not video_file or video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        if not title or not description:
            return jsonify({'error': 'Title and description are required'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a video file.'}), 400
        
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{video_file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        video_file.save(filepath)
        
        try:
            # Extract transcript with Whisper
            whisper_start = time.time()
            transcript_result = whisper_extractor.process_video(
                video_path=filepath,
                title=title,
                description=description
            )
            whisper_time = time.time() - whisper_start
            
            # Check if Whisper processing was successful
            if transcript_result is None:
                return jsonify({'error': 'Whisper transcript extraction failed'}), 500
            
            # Analyze with EthicalEye
            ethical_start = time.time()
            safety_analysis = analyze_text_with_ethical_eye(transcript_result['transcript']['text'])
            ethical_time = time.time() - ethical_start
            
            # Compile complete results
            total_time = time.time() - start_time
            
            results = {
                'video_metadata': transcript_result['video_info'],
                'transcript_data': {
                    'text': transcript_result['transcript']['text'],
                    'language': transcript_result['transcript'].get('language', 'unknown'),
                    'character_count': len(transcript_result['transcript']['text']),
                    'segment_count': len(transcript_result['transcript'].get('segments', []))
                },
                'safety_analysis': safety_analysis,
                'processing_times': {
                    'whisper_extraction': round(whisper_time, 2),
                    'ethical_analysis': round(ethical_time, 2),
                    'total': round(total_time, 2)
                },
                'processing_time_total': total_time,
                'timestamp': datetime.now().isoformat()
            }
            
            return jsonify(results)
            
        finally:
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
    
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'running',
        'ethical_eye_loaded': ethical_eye_model is not None,
        'whisper_loaded': whisper_extractor is not None,
        'whisper_available': WHISPER_AVAILABLE
    })

@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """API endpoint for video analysis using Whisper + EthicalEye - returns only safe/not safe"""
    try:
        # Check if models are loaded
        if not ethical_eye_tokenizer or not ethical_eye_model:
            return jsonify({'error': 'EthicalEye model not loaded'}), 500
        
        if not whisper_extractor:
            return jsonify({'error': 'Whisper model not loaded'}), 500
        
        # Get form data
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        
        if not video_file or video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        if not title or not description:
            return jsonify({'error': 'Title and description are required'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a video file.'}), 400
        
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{video_file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        video_file.save(filepath)
        
        try:
            # Extract transcript with Whisper
            transcript_result = whisper_extractor.process_video(
                video_path=filepath,
                title=title,
                description=description
            )
            
            if transcript_result is None:
                return jsonify({'error': 'Whisper transcript extraction failed'}), 500
            
            # Get the transcript text
            transcript_text = transcript_result['transcript']['text']
            
            if len(transcript_text) > 2000:
                transcript_text = transcript_text[:2000]  # Truncate if too long
            
            # Analyze with EthicalEye
            safety_analysis = analyze_text_with_ethical_eye(transcript_text)
            
            # Return only safe/not safe result
            result = {
                'status': 'success',
                'result': 'safe' if safety_analysis['is_safe'] else 'not safe',
                'confidence': round(safety_analysis['confidence'], 3),
                'text_length': len(transcript_text),
                'language': transcript_result['transcript'].get('language', 'unknown')
            }
            
            return jsonify(result)
            
        finally:
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': f'Processing failed: {str(e)}'
        }), 500

@app.route('/api/analyze-form', methods=['POST'])
def api_analyze_form():
    """API endpoint for video analysis using form data - accepts video, title, description"""
    try:
        # Check if models are loaded
        if not ethical_eye_tokenizer or not ethical_eye_model:
            return jsonify({'error': 'EthicalEye model not loaded'}), 500
        
        if not whisper_extractor:
            return jsonify({'error': 'Whisper model not loaded'}), 500
        
        # Get form data
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        
        if not video_file or video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        if not title or not description:
            return jsonify({'error': 'Title and description are required'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a video file.'}), 400
        
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{video_file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        video_file.save(filepath)
        
        try:
            # Extract transcript with Whisper
            transcript_result = whisper_extractor.process_video(
                video_path=filepath,
                title=title,
                description=description
            )
            
            if transcript_result is None:
                return jsonify({'error': 'Whisper transcript extraction failed'}), 500
            
            # Get the transcript text
            transcript_text = transcript_result['transcript']['text']
            
            if len(transcript_text) > 2000:
                transcript_text = transcript_text[:2000]  # Truncate if too long
            
            # Analyze with EthicalEye
            safety_analysis = analyze_text_with_ethical_eye(transcript_text)
            
            # Return only safe/not safe result
            result = {
                'status': 'success',
                'result': 'safe' if safety_analysis['is_safe'] else 'not safe',
                'confidence': round(safety_analysis['confidence'], 3),
                'text_length': len(transcript_text),
                'language': transcript_result['transcript'].get('language', 'unknown')
            }
            
            return jsonify(result)
            
        finally:
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': f'Processing failed: {str(e)}'
        }), 500

@app.route('/api/analyze-video', methods=['POST'])
def api_analyze_video():
    """API endpoint for video analysis - returns only safe/not safe"""
    try:
        # Check if models are loaded
        if not ethical_eye_tokenizer or not ethical_eye_model:
            return jsonify({'error': 'EthicalEye model not loaded'}), 500
        
        if not whisper_extractor:
            return jsonify({'error': 'Whisper model not loaded'}), 500
        
        # Get form data
        if 'video' not in request.files:
            return jsonify({'error': 'No video file provided'}), 400
        
        video_file = request.files['video']
        title = request.form.get('title', '').strip()
        description = request.form.get('description', '').strip()
        
        if not video_file or video_file.filename == '':
            return jsonify({'error': 'No video file selected'}), 400
        
        if not title or not description:
            return jsonify({'error': 'Title and description are required'}), 400
        
        if not allowed_file(video_file.filename):
            return jsonify({'error': 'Invalid file type. Please upload a video file.'}), 400
        
        # Save uploaded file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{video_file.filename}"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        video_file.save(filepath)
        
        try:
            # Extract transcript with Whisper
            transcript_result = whisper_extractor.process_video(
                video_path=filepath,
                title=title,
                description=description
            )
            
            if transcript_result is None:
                return jsonify({'error': 'Whisper transcript extraction failed'}), 500
            
            # Analyze with EthicalEye
            safety_analysis = analyze_text_with_ethical_eye(transcript_result['transcript']['text'])
            
            # Return only safe/not safe result
            result = {
                'status': 'success',
                'result': 'safe' if safety_analysis['is_safe'] else 'not safe',
                'confidence': round(safety_analysis['confidence'], 3),
                'text_length': len(transcript_result['transcript']['text']),
                'language': transcript_result['transcript'].get('language', 'unknown')
            }
            
            return jsonify(result)
            
        finally:
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': f'Processing failed: {str(e)}'
        }), 500

if __name__ == '__main__':
    print("🚀 Starting Integrated Video Content Safety Analyzer...")
    print("=" * 60)
    
    # Load models
    ethical_eye_loaded = load_ethical_eye_model()
    whisper_loaded = load_whisper_model() if WHISPER_AVAILABLE else False
    
    if not ethical_eye_loaded:
        print("❌ Failed to load EthicalEye model. Exiting.")
        sys.exit(1)
    
    if not whisper_loaded:
        print("❌ Failed to load Whisper model. Exiting.")
        sys.exit(1)
    
    print("=" * 60)
    print("✅ All models loaded successfully!")
    print("🌐 Starting Flask server...")
    print("📱 Open http://localhost:5013 in your browser")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 60)
    
    # Run the Flask app
    app.run(
        host='0.0.0.0',
        port=5013,
        debug=True,
        threaded=True
    ) 