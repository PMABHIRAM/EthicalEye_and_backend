#!/usr/bin/env python3
"""
API Example - EthicalEye Video Content Safety Analyzer
====================================================

This script demonstrates how to use the updated API endpoint
that takes video files and uses Whisper to extract transcripts.
"""

import requests
import os

def test_api_with_video(video_path, title, description):
    """Test the API with a video file"""
    print(f"🎬 Testing API with video: {video_path}")
    print(f"   Title: {title}")
    print(f"   Description: {description}")
    
    try:
        # Check if video file exists
        if not os.path.exists(video_path):
            print(f"   ❌ Video file not found: {video_path}")
            return
        
        # Prepare the request
        with open(video_path, 'rb') as video_file:
            files = {'video': video_file}
            data = {
                'title': title,
                'description': description
            }
            
            # Make the API call
            print("   🔄 Processing video...")
            response = requests.post(
                'http://localhost:5000/api/analyze',
                files=files,
                data=data,
                timeout=120  # 2 minutes timeout for video processing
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
                
    except Exception as e:
        print(f"   ❌ Request failed: {e}")

def show_api_usage():
    """Show how to use the API"""
    print("\n📚 API Usage Examples")
    print("=" * 50)
    
    print("\n1️⃣ Python Example:")
    print("""
import requests

# Prepare video file and metadata
with open('your_video.mp4', 'rb') as video_file:
    files = {'video': video_file}
    data = {
        'title': 'My Video Title',
        'description': 'This video explains programming concepts'
    }
    
    # Make API call
    response = requests.post('http://localhost:5000/api/analyze', 
                           files=files, data=data)
    result = response.json()
    
    print(f"Content is: {result['result']}")
    print(f"Confidence: {result['confidence']}")
""")
    
    print("\n2️⃣ JavaScript Example:")
    print("""
// Using FormData for video upload
const formData = new FormData();
formData.append('video', videoFile);
formData.append('title', 'Video Title');
formData.append('description', 'Video Description');

const response = await fetch('http://localhost:5000/api/analyze', {
    method: 'POST',
    body: formData
});

const result = await response.json();
console.log(`Content is: ${result.result}`);
""")
    
    print("\n3️⃣ curl Example:")
    print("""
curl -X POST http://localhost:5000/api/analyze \\
  -F "video=@your_video.mp4" \\
  -F "title=Video Title" \\
  -F "description=Video Description"
""")

def main():
    """Main function"""
    print("🎬 EthicalEye Video Analysis API Example")
    print("=" * 50)
    print("This API now takes video files and uses Whisper to extract transcripts!")
    print("=" * 50)
    
    # Example usage (commented out since we don't have test videos)
    print("\n📝 To test with actual videos, uncomment the lines below:")
    print("""
    # test_api_with_video('safe_video.mp4', 'Educational Content', 'Programming tutorial')
    # test_api_with_video('unsafe_video.mp4', 'Controversial Content', 'Content with issues')
    # test_api_with_video('neutral_video.mp4', 'Weather Report', 'Daily weather update')
    """)
    
    # Show usage examples
    show_api_usage()
    
    print("\n" + "=" * 50)
    print("✅ API Example Complete!")
    print("📖 See API_DOCUMENTATION.md for detailed documentation")
    print("🌐 Web Interface: http://localhost:5000")
    print("=" * 50)

if __name__ == "__main__":
    main() 