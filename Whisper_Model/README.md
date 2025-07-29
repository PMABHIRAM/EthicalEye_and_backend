# Video Analysis Pipeline with Whisper & Text Validation

Complete pipeline for extracting transcripts from videos using OpenAI's Whisper and validating the content for educational quality.

## 🎯 Overview

This system provides an end-to-end solution for:

1. **Video Transcript Extraction** - Using OpenAI Whisper to convert video audio to text
2. **Content Validation** - Analyzing transcripts for educational quality, safety, and relevance
3. **Automated Analysis** - Complete pipeline from video file to validation results

## 🏗️ Architecture

```
Video File → Audio Extraction → Whisper Transcription → Text Validation → Results
    📹            🎵                    📝                   🔍            📊
```

### Components:

- **`whisper_extractor.py`** - Video to transcript extraction using Whisper
- **`validation_bridge.py`** - Bridge between Python and Node.js validation system  
- **`video_analysis_pipeline.py`** - Complete end-to-end pipeline
- **`setup.py`** - Installation and testing script

## 🚀 Quick Start

### 1. Prerequisites

```bash
# Python 3.7+ required
python --version

# Node.js required (for text validation)
node --version
```

### 2. Installation

```bash
# Navigate to Whisper_Model directory
cd Whisper_Model

# Install Python dependencies
python setup.py

# Test the installation
python setup.py --test
```

### 3. Basic Usage

```bash
# Analyze a video file
python video_analysis_pipeline.py \
    --video "your_video.mp4" \
    --title "Course Title" \
    --description "Course description explaining what the video teaches"
```

## 📋 Detailed Usage

### Complete Pipeline (Recommended)

```bash
python video_analysis_pipeline.py \
    --video lecture.mp4 \
    --title "JavaScript Functions Tutorial" \
    --description "Learn how to create and use functions in JavaScript programming" \
    --model base \
    --language en \
    --output-dir results/
```

**Parameters:**
- `--video` (required): Path to video file
- `--title` (required): Video/course title
- `--description` (required): Description of video content
- `--model`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large`)
- `--language`: Language code (auto-detect if not specified)
- `--output-dir`: Output directory for results

### Individual Components

#### 1. Extract Transcript Only

```bash
python whisper_extractor.py \
    --video lecture.mp4 \
    --title "JavaScript Tutorial" \
    --description "Learn JavaScript basics" \
    --model base \
    --output transcript.json
```

#### 2. Validate Existing Transcript

```bash
python validation_bridge.py \
    --whisper-output transcript.json
```

#### 3. Direct Text Validation

```bash
python validation_bridge.py \
    --transcript "Today we'll learn about programming..." \
    --title "Programming Course" \
    --description "Introduction to programming concepts"
```

## 🎛️ Configuration Options

### Whisper Models

| Model | Size | Speed | Accuracy | Use Case |
|-------|------|-------|----------|----------|
| `tiny` | 32MB | Fastest | Basic | Quick testing |
| `base` | 74MB | Fast | Good | Balanced (default) |
| `small` | 244MB | Medium | Better | Higher accuracy needed |
| `medium` | 769MB | Slow | High | Professional use |
| `large` | 1550MB | Slowest | Best | Maximum accuracy |

### Supported Video Formats

- MP4, AVI, MOV, MKV, WMV, FLV, WebM, M4V

### Language Codes

Auto-detection available, or specify:
- `en` - English
- `es` - Spanish  
- `fr` - French
- `de` - German
- `zh` - Chinese
- And many more...

## 📊 Output Format

### Complete Analysis Results

```json
{
  "video_info": {
    "file_name": "lecture.mp4",
    "file_size": 104857600,
    "title": "JavaScript Functions",
    "description": "Learn JavaScript functions"
  },
  "transcript_extraction": {
    "text": "Welcome to our JavaScript tutorial...",
    "language": "en",
    "model_used": "base",
    "extraction_time": 45.2
  },
  "validation_results": {
    "overall": {
      "isValid": true,
      "summary": "All validation checks passed"
    },
    "relatedness": {
      "isRelated": true,
      "similarity": 0.8234
    },
    "educational": {
      "isEducational": true,
      "combinedScore": 0.7891
    },
    "relevance": {
      "isRelevant": true,
      "relevanceScore": 0.8456
    },
    "safety": {
      "isSafe": true,
      "safetyScore": 0.9567
    }
  },
  "analysis_summary": {
    "is_valid_content": true,
    "transcript_length": 2340,
    "detected_language": "en",
    "processing_time_total": 67.8
  }
}
```

### Validation Criteria

The system validates content across 5 dimensions:

1. **Metadata Relatedness** (0.15+ threshold)
   - Transcript content matches title/description
   - Uses TF-IDF similarity and keyword overlap

2. **Educational Content** (0.15+ threshold)
   - Contains educational language and patterns
   - Positive/neutral tone
   - Instructional sequences

3. **Topic Relevance** (0.5+ threshold)
   - Content stays focused on topic
   - Low topic drift
   - Coherent subject matter

4. **Content Safety** (0.6+ threshold)
   - No hate speech or inappropriate language
   - Professional tone
   - Safe for work environment

## 🛠️ Advanced Usage

### Batch Processing

```bash
# Process multiple videos
for video in *.mp4; do
    python video_analysis_pipeline.py \
        --video "$video" \
        --title "$(basename "$video" .mp4)" \
        --description "Educational video content" \
        --output-dir "batch_results/"
done
```

### Custom Validation Path

```bash
python video_analysis_pipeline.py \
    --video lecture.mp4 \
    --title "Course Title" \
    --description "Course description" \
    --text-validation-path "/path/to/Text_Validation"
```

### Performance Optimization

```bash
# Fast processing (lower accuracy)
python video_analysis_pipeline.py \
    --video lecture.mp4 \
    --title "Title" \
    --description "Description" \
    --model tiny \
    --no-intermediate

# High accuracy (slower)
python video_analysis_pipeline.py \
    --video lecture.mp4 \
    --title "Title" \
    --description "Description" \
    --model large
```

## 🔧 Troubleshooting

### Common Issues

1. **Whisper Model Download Fails**
   ```bash
   # Check internet connection
   # Try smaller model first
   python whisper_extractor.py --model tiny ...
   ```

2. **Audio Extraction Error**
   ```bash
   # Install additional codecs
   pip install moviepy[optional]
   ```

3. **Node.js Validation Error**
   ```bash
   # Ensure Node.js is installed and Text_Validation directory exists
   node --version
   ls ../Text_Validation/
   ```

4. **Memory Issues**
   ```bash
   # Use smaller Whisper model
   python video_analysis_pipeline.py --model tiny ...
   ```

### Performance Tips

- Use `tiny` or `base` models for development/testing
- Use `small` or `medium` for production
- Use `large` only when maximum accuracy is required
- Enable GPU acceleration if available (PyTorch CUDA)

## 📁 Project Structure

```
Whisper_Model/
├── whisper_extractor.py          # Core Whisper transcription
├── validation_bridge.py          # Python-Node.js bridge
├── video_analysis_pipeline.py    # Complete pipeline
├── setup.py                      # Installation & testing
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── output/                        # Generated results
    ├── transcript_*.json          # Whisper outputs
    ├── validation_results_*.json  # Validation outputs
    └── analysis_complete_*.json   # Complete analysis
```

## 🔗 Integration with Text Validation

This system integrates with the Node.js text validation system in `../Text_Validation/`. The validation system:

- Uses local NLP processing (no external API calls)
- Provides 5-step validation process
- Returns detailed scoring and feedback
- Works offline/behind corporate firewalls

## 📊 Example Results

### Valid Educational Content
```
🎯 OVERALL: ✅ VALID
📝 Summary: All validation checks passed

📋 Detailed Scores:
   🔗 Metadata Related: ✅ PASS (0.823)
   📚 Educational Content: ✅ PASS (0.789)
   🎯 Topic Relevant: ✅ PASS (0.846)
   🛡️ Safe for Work: ✅ PASS (0.957)
```

### Invalid Content Example
```
🎯 OVERALL: ❌ INVALID  
📝 Summary: One or more validation checks failed

📋 Detailed Scores:
   🔗 Metadata Related: ❌ FAIL (0.123)
   📚 Educational Content: ✅ PASS (0.678)
   🎯 Topic Relevant: ❌ FAIL (0.234)
   🛡️ Safe for Work: ✅ PASS (0.890)
```

## 🎥 Example Commands

```bash
# Educational programming video
python video_analysis_pipeline.py \
    --video "python_tutorial.mp4" \
    --title "Python Programming Basics" \
    --description "Introduction to Python programming language covering variables, functions, and control structures"

# Science lecture
python video_analysis_pipeline.py \
    --video "physics_lecture.mp4" \
    --title "Newton's Laws of Motion" \
    --description "Understanding the fundamental laws of physics that describe motion and forces"

# Quick test with small model
python video_analysis_pipeline.py \
    --video "test.mp4" \
    --title "Test Content" \
    --description "Testing the analysis pipeline" \
    --model tiny
```

## 💡 Tips for Best Results

1. **Provide Accurate Metadata**
   - Use descriptive, specific titles
   - Include detailed descriptions
   - Match the actual video content

2. **Video Quality**
   - Clear audio improves transcription
   - Minimize background noise
   - Steady speaking pace

3. **Content Structure**
   - Well-organized educational content
   - Clear introduction and explanations
   - Consistent topic focus

4. **Validation Optimization**
   - Include educational keywords naturally
   - Maintain professional tone
   - Stay focused on the topic

## 🆘 Support

For issues or questions:

1. Check the troubleshooting section above
2. Run `python setup.py --test` to diagnose issues
3. Review output logs for specific error messages
4. Ensure all dependencies are properly installed

## 🔄 Updates and Maintenance

- Keep Whisper models updated: `pip install --upgrade openai-whisper`
- Update other dependencies: `pip install -r requirements.txt --upgrade`
- Check Node.js text validation system for updates

---

**Happy analyzing! 🎉** 