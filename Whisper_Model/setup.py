#!/usr/bin/env python3
"""
Setup Script for Video Analysis Pipeline
========================================

This script helps you set up and test the video analysis pipeline.

Usage: python setup.py [--test]
"""

import subprocess
import sys
import os
from pathlib import Path
import json

def check_python_version():
    """Check if Python version is compatible."""
    print("🐍 Checking Python version...")
    
    if sys.version_info < (3, 7):
        print("❌ Python 3.7 or higher is required")
        return False
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return True

def check_node_js():
    """Check if Node.js is available."""
    print("🟢 Checking Node.js...")
    
    try:
        result = subprocess.run(['node', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ Node.js {result.stdout.strip()}")
            return True
        else:
            print("❌ Node.js not found")
            return False
    except FileNotFoundError:
        print("❌ Node.js not found")
        return False

def install_python_dependencies():
    """Install Python dependencies."""
    print("📦 Installing Python dependencies...")
    
    try:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'], 
                      check=True)
        print("✅ Python dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install Python dependencies: {e}")
        return False

def check_text_validation():
    """Check if text validation system is available."""
    print("🔍 Checking text validation system...")
    
    text_validation_path = Path("../")
    
    if not text_validation_path.exists():
        print(f"❌ Text validation directory not found: {text_validation_path}")
        return False
    
    validator_file = text_validation_path / "textValidatorSimple.js"
    if not validator_file.exists():
        print(f"❌ Validator script not found: {validator_file}")
        return False
    
    print(f"✅ Text validation system found")
    return True

def test_whisper_import():
    """Test if Whisper can be imported."""
    print("🎙️ Testing Whisper import...")
    
    try:
        import whisper
        print("✅ Whisper imported successfully")
        return True
    except ImportError as e:
        print(f"❌ Failed to import Whisper: {e}")
        return False

def test_other_imports():
    """Test other required imports."""
    print("📚 Testing other imports...")
    
    required_modules = [
        'moviepy',
        'numpy',
        'torch',
        'torchaudio'
    ]
    
    for module in required_modules:
        try:
            __import__(module)
            print(f"   ✅ {module}")
        except ImportError as e:
            print(f"   ❌ {module}: {e}")
            return False
    
    return True

def create_test_video():
    """Create a simple test video for testing."""
    print("🎬 Creating test video...")
    
    try:
        from moviepy.editor import ColorClip, TextClip, CompositeVideoClip
        import numpy as np
        
        # Create a simple 10-second video with text
        duration = 10
        
        # Background clip
        background = ColorClip(size=(640, 480), color=(50, 50, 50), duration=duration)
        
        # Text clip
        text = TextClip("This is a test video for the analysis pipeline. "
                       "We are testing the transcript extraction and validation system. "
                       "This video contains educational content about testing procedures.",
                       fontsize=30, color='white', size=(600, 400)).set_duration(duration)
        
        # Composite video
        video = CompositeVideoClip([background, text.set_position('center')])
        
        # Export
        test_video_path = "test_video.mp4"
        video.write_videofile(test_video_path, fps=24, verbose=False, logger=None)
        
        print(f"✅ Test video created: {test_video_path}")
        return test_video_path
        
    except Exception as e:
        print(f"❌ Failed to create test video: {e}")
        return None

def run_pipeline_test():
    """Run a quick test of the pipeline."""
    print("🧪 Running pipeline test...")
    
    # Check if we have a test video
    test_video = "test_video.mp4"
    if not os.path.exists(test_video):
        test_video = create_test_video()
        if test_video is None:
            print("❌ Cannot create test video for pipeline test")
            return False
    
    try:
        # Import our modules
        from whisper_extractor import WhisperTranscriptExtractor
        from validation_bridge import ValidationBridge
        
        print("   📝 Testing Whisper extraction...")
        extractor = WhisperTranscriptExtractor(model_size="tiny")  # Use tiny for faster testing
        
        result = extractor.process_video(
            video_path=test_video,
            title="Test Video",
            description="A test video for the analysis pipeline"
        )
        
        if result is None:
            print("   ❌ Whisper extraction failed")
            return False
        
        print("   ✅ Whisper extraction successful")
        print(f"   📊 Transcript length: {len(result['transcript']['text'])} characters")
        
        print("   🔍 Testing validation bridge...")
        bridge = ValidationBridge()
        
        if not bridge.validate_setup():
            print("   ❌ Validation bridge setup failed")
            return False
        
        validation_result = bridge.validate_transcript(
            transcript=result['transcript']['text'],
            title="Test Video",
            description="A test video for the analysis pipeline"
        )
        
        if validation_result is None:
            print("   ❌ Validation failed")
            return False
        
        print("   ✅ Validation successful")
        print(f"   📊 Overall valid: {validation_result['overall']['isValid']}")
        
        print("✅ Pipeline test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 Video Analysis Pipeline Setup")
    print("="*40)
    
    # Check if this is a test run
    test_mode = '--test' in sys.argv
    
    if test_mode:
        print("🧪 Running in test mode\n")
    else:
        print("📦 Running full setup\n")
    
    success = True
    
    # Check Python version
    if not check_python_version():
        success = False
    
    # Check Node.js
    if not check_node_js():
        success = False
    
    # Install dependencies (skip in test mode)
    if not test_mode:
        if not install_python_dependencies():
            success = False
    
    # Check text validation system
    if not check_text_validation():
        success = False
    
    # Test imports
    if not test_whisper_import():
        success = False
    
    if not test_other_imports():
        success = False
    
    # Run pipeline test
    if success and test_mode:
        if not run_pipeline_test():
            success = False
    
    print("\n" + "="*40)
    if success:
        print("🎉 Setup completed successfully!")
        
        if not test_mode:
            print("\n📋 Next steps:")
            print("1. Test the system: python setup.py --test")
            print("2. Run pipeline: python video_analysis_pipeline.py --video your_video.mp4 --title 'Title' --description 'Description'")
            print("3. Check README.md for detailed usage instructions")
        else:
            print("\n✅ All tests passed! Your system is ready to use.")
    else:
        print("❌ Setup failed. Please fix the issues above.")
        sys.exit(1)

if __name__ == "__main__":
    main() 