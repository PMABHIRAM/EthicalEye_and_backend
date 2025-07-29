#!/usr/bin/env python3
"""
Simple Test Script
=================

Quick test of the validation bridge without requiring video files.
"""

import sys
import os

# Add Python user bin to path
user_bin_path = "/Users/sunkannagari.venkatesh/Library/Python/3.9/bin"
if user_bin_path not in os.environ.get('PATH', ''):
    os.environ['PATH'] = user_bin_path + ':' + os.environ.get('PATH', '')

def test_validation_bridge():
    """Test the validation bridge with sample text."""
    print("🧪 Testing Validation Bridge")
    print("=" * 30)
    
    try:
        from validation_bridge import ValidationBridge
        
        # Initialize bridge
        bridge = ValidationBridge()
        
        # Check setup
        if not bridge.validate_setup():
            print("❌ Validation bridge setup failed")
            return False
        
        print("✅ Validation bridge setup successful")
        
        # Test with sample educational content
        test_transcript = """
        Welcome to our programming tutorial. Today we will learn about variables and functions in JavaScript.
        First, let's understand what variables are. Variables are containers for storing data values.
        In JavaScript, you can create a variable using the var, let, or const keyword.
        For example, let message = 'Hello World'. This creates a variable called message.
        Now let's move on to functions. Functions are reusable blocks of code that perform specific tasks.
        """
        
        test_title = "JavaScript Programming Tutorial"
        test_description = "Learn the basics of JavaScript programming including variables and functions"
        
        print(f"📝 Testing with sample content...")
        print(f"   Title: {test_title}")
        print(f"   Description: {test_description}")
        print(f"   Transcript length: {len(test_transcript)} characters")
        
        # Run validation
        result = bridge.validate_transcript(
            transcript=test_transcript,
            title=test_title,
            description=test_description
        )
        
        if result:
            print("✅ Validation completed successfully!")
            bridge.print_validation_summary(result)
            return True
        else:
            print("❌ Validation failed")
            return False
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

def test_whisper_import():
    """Test Whisper import."""
    print("\n🎙️ Testing Whisper Import")
    print("=" * 25)
    
    try:
        import whisper
        print("✅ Whisper imported successfully")
        
        # Test model info
        from whisper_extractor import WhisperTranscriptExtractor
        extractor = WhisperTranscriptExtractor()
        models = extractor.get_model_info()
        
        print("🤖 Available models:")
        for model, info in models.items():
            print(f"   {model}: {info}")
        
        return True
        
    except ImportError as e:
        print(f"❌ Whisper import failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Whisper test failed: {e}")
        return False

def main():
    """Run simple tests."""
    print("🚀 Simple Pipeline Test")
    print("=" * 40)
    
    # Test Whisper
    whisper_ok = test_whisper_import()
    
    # Test validation bridge
    bridge_ok = test_validation_bridge()
    
    print("\n" + "=" * 40)
    if whisper_ok and bridge_ok:
        print("🎉 All tests passed! Your system is ready to use.")
        print("\n📋 Next steps:")
        print("1. Get a video file (MP4, AVI, etc.)")
        print("2. Run: python3 video_analysis_pipeline.py --video your_video.mp4 --title 'Your Title' --description 'Your Description'")
        print("3. Check the output/ directory for results")
        return True
    else:
        print("❌ Some tests failed. Check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 