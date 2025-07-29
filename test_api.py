#!/usr/bin/env python3
"""
API Test Script for EthicalEye Content Safety Analyzer
=====================================================

This script demonstrates how to use the API endpoints
for text and video content analysis.
"""

import requests
import json

def test_video_analysis():
    """Test the video analysis API endpoint"""
    print("🧪 Testing Video Analysis API")
    print("=" * 50)
    
    print("📝 Note: This test requires actual video files.")
    print("To test with real videos, create test videos with the following content:")
    print("1. Safe content: Educational programming tutorial")
    print("2. Unsafe content: Content with hate speech or offensive language")
    print("3. Neutral content: Weather report or daily activities")
    
    # Example test structure (commented out since we need actual video files)
    test_cases = [
        {
            "name": "Safe Educational Video",
            "video_file": "safe_educational_video.mp4",
            "title": "JavaScript Tutorial",
            "description": "Learn JavaScript programming basics"
        },
        {
            "name": "Unsafe Video with Hate Speech",
            "video_file": "unsafe_video.mp4", 
            "title": "Controversial Content",
            "description": "Video with problematic language"
        },
        {
            "name": "Neutral Video",
            "video_file": "neutral_video.mp4",
            "title": "Weather Report",
            "description": "Daily weather update"
        }
    ]
    
    print("\n📋 Test Cases Structure:")
    for i, test_case in enumerate(test_cases, 1):
        print(f"\n📝 Test {i}: {test_case['name']}")
        print(f"   Video: {test_case['video_file']}")
        print(f"   Title: {test_case['title']}")
        print(f"   Description: {test_case['description']}")
        
        # Uncomment to test with actual video files
        """
        try:
            with open(test_case['video_file'], 'rb') as video_file:
                files = {'video': video_file}
                data = {
                    'title': test_case['title'],
                    'description': test_case['description']
                }
                
                response = requests.post(
                    'http://localhost:5000/api/analyze',
                    files=files,
                    data=data,
                    timeout=60  # Longer timeout for video processing
                )
                
                if response.status_code == 200:
                    result = response.json()
                    status_emoji = "✅" if result['result'] == 'safe' else "⚠️"
                    print(f"   {status_emoji} Result: {result['result']}")
                    print(f"   📊 Confidence: {result['confidence']:.3f}")
                    print(f"   📏 Text Length: {result['text_length']} characters")
                    print(f"   🌐 Language: {result['language']}")
                else:
                    print(f"   ❌ Error: {response.status_code}")
                    print(f"   Response: {response.text}")
                    
        except FileNotFoundError:
            print(f"   ⚠️  Video file not found: {test_case['video_file']}")
        except Exception as e:
            print(f"   ❌ Request failed: {e}")
        """

def test_health_check():
    """Test the health check API endpoint"""
    print("\n🏥 Testing Health Check API")
    print("=" * 50)
    
    try:
        response = requests.get('http://localhost:5000/health', timeout=5)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Service Status:")
            print(f"   Status: {result['status']}")
            print(f"   EthicalEye Loaded: {result['ethical_eye_loaded']}")
            print(f"   Whisper Loaded: {result['whisper_loaded']}")
            print(f"   Whisper Available: {result['whisper_available']}")
        else:
            print(f"❌ Error: {response.status_code}")
            print(f"Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Request failed: {e}")

def show_api_usage_examples():
    """Show examples of how to use the API"""
    print("\n📚 API Usage Examples")
    print("=" * 50)
    
    print("\n1️⃣ Video Analysis (Python):")
    print("""
import requests

url = "http://localhost:5000/api/analyze"
files = {
    'video': open('your_video.mp4', 'rb')
}
data = {
    'title': 'Video Title',
    'description': 'Video Description'
}

response = requests.post(url, files=files, data=data)
result = response.json()
print(f"Result: {result['result']}")
print(f"Confidence: {result['confidence']}")
print(f"Text Length: {result['text_length']} characters")
print(f"Language: {result['language']}")
""")
    
    print("\n2️⃣ Video Analysis (Python):")
    print("""
import requests

url = "http://localhost:5000/api/analyze-video"
files = {
    'video': open('your_video.mp4', 'rb')
}
data = {
    'title': 'Video Title',
    'description': 'Video Description'
}

response = requests.post(url, files=files, data=data)
result = response.json()
print(f"Result: {result['result']}")
print(f"Confidence: {result['confidence']}")
print(f"Text Length: {result['text_length']} characters")
print(f"Language: {result['language']}")
""")
    
    print("\n3️⃣ Health Check (Python):")
    print("""
import requests

response = requests.get('http://localhost:5000/health')
result = response.json()
print(f"Service Status: {result['status']}")
print(f"Models Loaded: {result['ethical_eye_loaded'] and result['whisper_loaded']}")
""")
    
    print("\n4️⃣ Video Analysis (curl):")
    print("""
curl -X POST http://localhost:5000/api/analyze \\
  -F "video=@your_video.mp4" \\
  -F "title=Video Title" \\
  -F "description=Video Description"
""")
    
    print("\n5️⃣ Video Analysis (curl):")
    print("""
curl -X POST http://localhost:5000/api/analyze-video \\
  -F "video=@your_video.mp4" \\
  -F "title=Video Title" \\
  -F "description=Video Description"
""")

def main():
    """Main test function"""
    print("🚀 EthicalEye API Test Suite")
    print("=" * 50)
    print("Make sure the server is running: python3 integrated_app.py")
    print("=" * 50)
    
    # Test health check first
    test_health_check()
    
    # Test video analysis
    test_video_analysis()
    
    # Show usage examples
    show_api_usage_examples()
    
    print("\n" + "=" * 50)
    print("✅ API Testing Complete!")
    print("📖 See API_DOCUMENTATION.md for detailed documentation")
    print("🌐 Web Interface: http://localhost:5000")
    print("=" * 50)

if __name__ == "__main__":
    main() 