#!/usr/bin/env python3
"""
Video Analysis Pipeline
=======================

Complete pipeline for video transcript extraction and validation.
This script combines Whisper transcription with text validation analysis.

Usage: python video_analysis_pipeline.py --video <video_file> --title <title> --description <description>

Author: AI Assistant
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import time

# Import our custom modules
from whisper_extractor import WhisperTranscriptExtractor
from validation_bridge import ValidationBridge

class VideoAnalysisPipeline:
    def __init__(self, whisper_model="base", text_validation_path="../"):
        """
        Initialize the complete video analysis pipeline.
        
        Args:
            whisper_model (str): Whisper model size
            text_validation_path (str): Path to text validation directory
        """
        self.whisper_extractor = WhisperTranscriptExtractor(model_size=whisper_model)
        self.validation_bridge = ValidationBridge(text_validation_path)
        self.results = {}
        
    def validate_setup(self):
        """Validate that all components are available."""
        print("🔧 Validating pipeline setup...")
        
        # Check validation bridge setup
        if not self.validation_bridge.validate_setup():
            return False
        
        print("✅ All components validated successfully")
        return True
    
    def process_video_complete(self, video_path, title, description, language=None, 
                             save_intermediate=True, output_dir=None):
        """
        Complete pipeline: video → transcript → validation.
        
        Args:
            video_path (str): Path to video file
            title (str): Video/course title
            description (str): Video/course description
            language (str): Language code (optional)
            save_intermediate (bool): Save intermediate Whisper results
            output_dir (str): Output directory (optional)
            
        Returns:
            dict: Complete analysis results
        """
        start_time = time.time()
        
        try:
            print("🚀 Starting Video Analysis Pipeline")
            print("="*50)
            print(f"📹 Video: {os.path.basename(video_path)}")
            print(f"📄 Title: {title}")
            print(f"📖 Description: {description}")
            print(f"🤖 Whisper Model: {self.whisper_extractor.model_size}")
            print("="*50)
            
            # Setup output directory
            if output_dir is None:
                output_dir = Path("output")
            else:
                output_dir = Path(output_dir)
            
            output_dir.mkdir(exist_ok=True)
            
            # Generate base filename
            video_name = Path(video_path).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"{video_name}_{timestamp}"
            
            # Step 1: Extract transcript using Whisper
            print("\n📝 STEP 1: Extracting transcript with Whisper...")
            whisper_result = self.whisper_extractor.process_video(
                video_path=video_path,
                title=title,
                description=description,
                language=language
            )
            
            if whisper_result is None:
                raise Exception("Whisper transcription failed")
            
            transcript_text = whisper_result['transcript']['text']
            transcript_length = len(transcript_text)
            
            print(f"✅ Transcript extracted successfully")
            print(f"📊 Length: {transcript_length} characters")
            print(f"🗣️ Language: {whisper_result['transcript']['language']}")
            print(f"⏱️ Processing time: {whisper_result['transcript']['duration']} seconds")
            
            # Save intermediate Whisper results if requested
            whisper_output_path = None
            if save_intermediate:
                whisper_output_path = output_dir / f"whisper_{base_filename}.json"
                self.whisper_extractor.save_transcript(whisper_result, whisper_output_path)
            
            # Step 2: Validate transcript
            print("\n🔍 STEP 2: Validating transcript content...")
            validation_result = self.validation_bridge.validate_transcript(
                transcript=transcript_text,
                title=title,
                description=description
            )
            
            if validation_result is None:
                raise Exception("Text validation failed")
            
            print(f"✅ Validation completed successfully")
            
            # Step 3: Combine results
            print("\n📊 STEP 3: Generating final analysis...")
            
            end_time = time.time()
            total_duration = round(end_time - start_time, 2)
            
            complete_results = {
                'video_info': whisper_result['video_info'],
                'transcript_extraction': {
                    'text': transcript_text,
                    'language': whisper_result['transcript']['language'],
                    'segments': whisper_result['transcript']['segments'],
                    'model_used': whisper_result['transcript']['model_used'],
                    'extraction_time': whisper_result['transcript']['duration']
                },
                'validation_results': validation_result,
                'analysis_summary': {
                    'is_valid_content': validation_result['overall']['isValid'],
                    'validation_summary': validation_result['overall']['summary'],
                    'transcript_length': transcript_length,
                    'detected_language': whisper_result['transcript']['language'],
                    'processing_time_total': total_duration
                },
                'intermediate_files': {
                    'whisper_output': str(whisper_output_path) if whisper_output_path else None
                },
                'pipeline_info': {
                    'version': '1.0.0',
                    'processed_at': datetime.now().isoformat(),
                    'whisper_model': self.whisper_extractor.model_size,
                    'components': ['whisper_extractor', 'validation_bridge']
                }
            }
            
            self.results = complete_results
            return complete_results
            
        except Exception as e:
            print(f"\n❌ Pipeline failed: {str(e)}")
            return None
    
    def save_results(self, results, output_path):
        """Save complete results to JSON file."""
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Complete results saved to: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving results: {str(e)}")
            return False
    
    def print_analysis_summary(self, results):
        """Print a comprehensive analysis summary."""
        print("\n" + "="*70)
        print("📊 VIDEO ANALYSIS SUMMARY")
        print("="*70)
        
        # Video info
        video_info = results.get('video_info', {})
        print(f"\n🎬 VIDEO INFORMATION:")
        print(f"   📁 File: {video_info.get('file_name', 'N/A')}")
        print(f"   📏 Size: {video_info.get('file_size', 0) / (1024*1024):.1f} MB")
        print(f"   📄 Title: {video_info.get('title', 'N/A')}")
        print(f"   📖 Description: {video_info.get('description', 'N/A')}")
        
        # Transcript info
        transcript_info = results.get('transcript_extraction', {})
        print(f"\n📝 TRANSCRIPT EXTRACTION:")
        print(f"   📊 Length: {len(transcript_info.get('text', ''))} characters")
        print(f"   🗣️ Language: {transcript_info.get('language', 'N/A')}")
        print(f"   🤖 Model: {transcript_info.get('model_used', 'N/A')}")
        print(f"   ⏱️ Time: {transcript_info.get('extraction_time', 0)} seconds")
        
        # Validation results
        validation = results.get('validation_results', {})
        overall = validation.get('overall', {})
        
        print(f"\n🔍 CONTENT VALIDATION:")
        print(f"   🎯 Overall Result: {overall.get('isValid', False) and '✅ VALID' or '❌ INVALID'}")
        print(f"   📝 Summary: {overall.get('summary', 'N/A')}")
        
        # Detailed validation scores
        checks = [
            ('relatedness', '🔗 Metadata Related', 'similarity'),
            ('educational', '📚 Educational Content', 'combinedScore'),
            ('relevance', '🎯 Topic Relevant', 'relevanceScore'),
            ('safety', '🛡️ Safe for Work', 'safetyScore')
        ]
        
        print(f"\n   📋 Detailed Scores:")
        for key, label, score_key in checks:
            check_result = validation.get(key, {})
            
            # Get the appropriate status field
            if key == 'relatedness':
                is_valid = check_result.get('isRelated', False)
            elif key == 'educational':
                is_valid = check_result.get('isEducational', False)
            elif key == 'relevance':
                is_valid = check_result.get('isRelevant', False)
            else:  # safety
                is_valid = check_result.get('isSafe', False)
            
            score = check_result.get(score_key, 0)
            status = '✅ PASS' if is_valid else '❌ FAIL'
            print(f"      {label}: {status} ({score:.3f})")
        
        # Performance info
        summary = results.get('analysis_summary', {})
        print(f"\n⚡ PERFORMANCE:")
        print(f"   ⏱️ Total Time: {summary.get('processing_time_total', 0)} seconds")
        print(f"   📊 Success Rate: {summary.get('is_valid_content', False) and '100%' or '0%'}")
        
        # Show transcript preview
        transcript_text = transcript_info.get('text', '')
        if transcript_text:
            preview = transcript_text[:200].replace('\n', ' ')
            print(f"\n📖 TRANSCRIPT PREVIEW:")
            print(f"   \"{preview}...\"")
        
        print("="*70)
    
    def get_pipeline_info(self):
        """Get information about the pipeline configuration."""
        return {
            'whisper_model': self.whisper_extractor.model_size,
            'whisper_models_available': self.whisper_extractor.get_model_info(),
            'text_validation_path': str(self.validation_bridge.text_validation_path),
            'supported_video_formats': self.whisper_extractor.supported_formats
        }

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Complete video analysis pipeline: transcription + validation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python video_analysis_pipeline.py --video lecture.mp4 --title "Python Basics" --description "Introduction to Python programming"
  python video_analysis_pipeline.py --video course.mp4 --title "ML Course" --description "Machine Learning" --model small --language en --output-dir results/
        """
    )
    
    # Required arguments
    parser.add_argument('--video', required=True, help='Path to video file')
    parser.add_argument('--title', required=True, help='Video/course title')
    parser.add_argument('--description', required=True, help='Video/course description')
    
    # Optional arguments
    parser.add_argument('--model', default='base', choices=['tiny', 'base', 'small', 'medium', 'large'],
                       help='Whisper model size (default: base)')
    parser.add_argument('--language', help='Language code (e.g., en, es, fr). Auto-detect if not specified')
    parser.add_argument('--output-dir', default='output', help='Output directory (default: output/)')
    parser.add_argument('--no-intermediate', action='store_true', 
                       help='Do not save intermediate Whisper results')
    parser.add_argument('--text-validation-path', default='../',
                       help='Path to text validation directory')
    
    args = parser.parse_args()
    
    # Validate video file exists
    if not os.path.exists(args.video):
        print(f"❌ Video file not found: {args.video}")
        sys.exit(1)
    
    # Initialize pipeline
    pipeline = VideoAnalysisPipeline(
        whisper_model=args.model,
        text_validation_path=args.text_validation_path
    )
    
    # Validate setup
    if not pipeline.validate_setup():
        print("❌ Pipeline setup validation failed")
        sys.exit(1)
    
    # Show pipeline info
    info = pipeline.get_pipeline_info()
    print(f"\n🔧 PIPELINE CONFIGURATION:")
    print(f"   🤖 Whisper Model: {info['whisper_model']}")
    print(f"   🔍 Text Validation: {info['text_validation_path']}")
    print(f"   📁 Supported Formats: {', '.join(info['supported_video_formats'])}")
    
    # Process video
    results = pipeline.process_video_complete(
        video_path=args.video,
        title=args.title,
        description=args.description,
        language=args.language,
        save_intermediate=not args.no_intermediate,
        output_dir=args.output_dir
    )
    
    if results is None:
        print("❌ Video analysis pipeline failed")
        sys.exit(1)
    
    # Generate output filename
    video_name = Path(args.video).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"analysis_complete_{video_name}_{timestamp}.json"
    output_path = Path(args.output_dir) / output_filename
    
    # Save complete results
    if pipeline.save_results(results, output_path):
        # Print analysis summary
        pipeline.print_analysis_summary(results)
        
        print(f"\n🎉 Video analysis completed successfully!")
        print(f"💾 Complete results: {output_path}")
        
        # Show next steps based on validation result
        if results['analysis_summary']['is_valid_content']:
            print("\n✅ NEXT STEPS: Your content passed validation and is ready for use!")
        else:
            print("\n⚠️ NEXT STEPS: Review validation details and improve content as needed.")
            print("   Check the detailed scores above for specific improvement areas.")
        
    else:
        print("❌ Failed to save complete results")
        sys.exit(1)

if __name__ == "__main__":
    main() 