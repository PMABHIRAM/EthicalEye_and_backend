#!/usr/bin/env python3
"""
Whisper Video Transcript Extractor
==================================

This script extracts transcripts from video files using OpenAI's Whisper model.
It processes video files, extracts audio, transcribes the content, and prepares
the data for text validation.

Author: AI Assistant
Usage: python whisper_extractor.py --video <video_file> --title <title> --description <description>
"""

import whisper
import argparse
import json
import os
import sys
from pathlib import Path
from moviepy.editor import VideoFileClip
import tempfile
import time
from datetime import datetime

class WhisperTranscriptExtractor:
    def __init__(self, model_size="base"):
        """
        Initialize the Whisper transcript extractor.
        
        Args:
            model_size (str): Whisper model size ('tiny', 'base', 'small', 'medium', 'large')
        """
        self.model_size = model_size
        self.model = None
        self.supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm', '.m4v']
        
    def load_model(self):
        """Load the Whisper model."""
        try:
            print(f"🚀 Loading Whisper model ({self.model_size})...")
            self.model = whisper.load_model(self.model_size)
            print("✅ Whisper model loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading Whisper model: {str(e)}")
            return False
    
    def extract_audio(self, video_path, output_audio_path=None):
        """
        Extract audio from video file.
        
        Args:
            video_path (str): Path to the video file
            output_audio_path (str): Path for output audio file (optional)
            
        Returns:
            str: Path to extracted audio file
        """
        try:
            print(f"🎵 Extracting audio from video: {video_path}")
            
            # Create temporary audio file if no output path specified
            if output_audio_path is None:
                temp_dir = tempfile.gettempdir()
                timestamp = int(time.time())
                output_audio_path = os.path.join(temp_dir, f"temp_audio_{timestamp}.wav")
            
            # Extract audio using moviepy
            video = VideoFileClip(video_path)
            audio = video.audio
            audio.write_audiofile(output_audio_path, verbose=False, logger=None)
            
            # Close clips to free memory
            audio.close()
            video.close()
            
            print(f"✅ Audio extracted successfully: {output_audio_path}")
            return output_audio_path
            
        except Exception as e:
            print(f"❌ Error extracting audio: {str(e)}")
            return None
    
    def transcribe_audio(self, audio_path, language=None):
        """
        Transcribe audio using Whisper.
        
        Args:
            audio_path (str): Path to the audio file
            language (str): Language code (optional, auto-detect if None)
            
        Returns:
            dict: Transcription result with text and metadata
        """
        try:
            if self.model is None:
                print("❌ Whisper model not loaded. Call load_model() first.")
                return None
            
            print(f"🎙️ Transcribing audio: {audio_path}")
            start_time = time.time()
            
            # Transcribe using Whisper
            if language:
                result = self.model.transcribe(audio_path, language=language)
            else:
                result = self.model.transcribe(audio_path)
            
            end_time = time.time()
            duration = round(end_time - start_time, 2)
            
            # Process the result
            transcript_data = {
                'text': result['text'].strip(),
                'language': result['language'],
                'segments': result['segments'],
                'duration': duration,
                'model_used': self.model_size,
                'timestamp': datetime.now().isoformat()
            }
            
            print(f"✅ Transcription completed in {duration} seconds")
            print(f"📝 Language detected: {result['language']}")
            print(f"📊 Text length: {len(transcript_data['text'])} characters")
            
            return transcript_data
            
        except Exception as e:
            print(f"❌ Error during transcription: {str(e)}")
            return None
    
    def process_video(self, video_path, title, description, language=None, keep_audio=False):
        """
        Complete pipeline: extract audio from video and transcribe.
        
        Args:
            video_path (str): Path to the video file
            title (str): Video/course title
            description (str): Video/course description
            language (str): Language code (optional)
            keep_audio (bool): Whether to keep extracted audio file
            
        Returns:
            dict: Complete result with transcript and metadata
        """
        try:
            # Validate video file
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"Video file not found: {video_path}")
            
            file_ext = Path(video_path).suffix.lower()
            if file_ext not in self.supported_formats:
                raise ValueError(f"Unsupported video format: {file_ext}")
            
            print(f"\n🎬 Processing video: {os.path.basename(video_path)}")
            print(f"📄 Title: {title}")
            print(f"📖 Description: {description}")
            
            # Load model if not already loaded
            if self.model is None:
                if not self.load_model():
                    return None
            
            # Extract audio
            audio_path = self.extract_audio(video_path)
            if audio_path is None:
                return None
            
            try:
                # Transcribe audio
                transcript_data = self.transcribe_audio(audio_path, language)
                if transcript_data is None:
                    return None
                
                # Prepare final result
                result = {
                    'video_info': {
                        'file_path': video_path,
                        'file_name': os.path.basename(video_path),
                        'file_size': os.path.getsize(video_path),
                        'title': title,
                        'description': description
                    },
                    'transcript': transcript_data,
                    'metadata': {
                        'name': title,
                        'description': description
                    },
                    'processing_info': {
                        'model_size': self.model_size,
                        'processed_at': datetime.now().isoformat(),
                        'audio_extracted': True
                    }
                }
                
                return result
                
            finally:
                # Clean up temporary audio file
                if not keep_audio and os.path.exists(audio_path):
                    try:
                        os.remove(audio_path)
                        print(f"🗑️ Cleaned up temporary audio file")
                    except:
                        pass
        
        except Exception as e:
            print(f"❌ Error processing video: {str(e)}")
            return None
    
    def save_transcript(self, result, output_path):
        """
        Save transcript result to JSON file.
        
        Args:
            result (dict): Transcript result from process_video()
            output_path (str): Path for output JSON file
            
        Returns:
            bool: Success status
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Transcript saved to: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving transcript: {str(e)}")
            return False
    
    def get_model_info(self):
        """Get information about available Whisper models."""
        models_info = {
            'tiny': 'Fastest, least accurate (~32MB)',
            'base': 'Good balance of speed and accuracy (~74MB)', 
            'small': 'Better accuracy, slower (~244MB)',
            'medium': 'High accuracy, slower (~769MB)',
            'large': 'Best accuracy, slowest (~1550MB)'
        }
        return models_info

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Extract transcript from video using Whisper',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python whisper_extractor.py --video lecture.mp4 --title "Python Basics" --description "Introduction to Python"
  python whisper_extractor.py --video course.mp4 --title "ML Course" --description "Machine Learning" --model small --language en
        """
    )
    
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--title', required=True, help='Video/course title')
    parser.add_argument('--description', required=True, help='Video/course description')
    parser.add_argument('--model', default='base', choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Whisper model size (default: base)')
    parser.add_argument('--language', help='Language code (e.g., en, es, fr). Auto-detect if not specified')
    parser.add_argument('--output', help='Output JSON file path (default: auto-generated)')
    parser.add_argument('--keep-audio', action='store_true', help='Keep extracted audio file')
    
    args = parser.parse_args()
    
    # Create extractor
    extractor = WhisperTranscriptExtractor(model_size=args.model)
    
    # Show model info
    print("🤖 Available Whisper Models:")
    for model, info in extractor.get_model_info().items():
        marker = "👈" if model == args.model else "  "
        print(f"   {marker} {model}: {info}")
    print()
    
    # Process video
    result = extractor.process_video(
        video_path=args.video,
        title=args.title,
        description=args.description,
        language=args.language,
        keep_audio=args.keep_audio
    )
    
    if result is None:
        print("❌ Failed to process video")
        sys.exit(1)
    
    # Generate output filename if not specified
    if args.output is None:
        video_name = Path(args.video).stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"transcript_{video_name}_{timestamp}.json"
    
    # Save result
    if extractor.save_transcript(result, args.output):
        print(f"\n🎉 Successfully processed video!")
        print(f"📝 Transcript: {len(result['transcript']['text'])} characters")
        print(f"💾 Saved to: {args.output}")
        
        # Show preview of transcript
        preview = result['transcript']['text'][:200]
        print(f"\n📖 Preview: {preview}...")
        
    else:
        print("❌ Failed to save transcript")
        sys.exit(1)

if __name__ == "__main__":
    main() 