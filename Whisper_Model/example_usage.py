#!/usr/bin/env python3
"""
Example Usage of Video Analysis Pipeline
=======================================

This script demonstrates how to use the video analysis pipeline
with different scenarios and configurations.

Run: python example_usage.py
"""

import os
import sys
from pathlib import Path

# Import our pipeline
from video_analysis_pipeline import VideoAnalysisPipeline

def example_basic_usage():
    """Basic example of video analysis."""
    print("📚 Example 1: Basic Video Analysis")
    print("="*40)
    
    # Initialize pipeline
    pipeline = VideoAnalysisPipeline(whisper_model="tiny")  # Use tiny for demo
    
    # Check if setup is valid
    if not pipeline.validate_setup():
        print("❌ Setup validation failed. Please run 'python setup.py' first.")
        return
    
    # Example video path (you would replace this with your actual video)
    video_path = "your_video.mp4"
    
    if not os.path.exists(video_path):
        print(f"📹 Video file not found: {video_path}")
        print("   Please replace 'your_video.mp4' with path to your video file")
        return
    
    # Example metadata
    title = "Introduction to Machine Learning"
    description = "This video covers the basics of machine learning, including supervised and unsupervised learning algorithms"
    
    print(f"📄 Title: {title}")
    print(f"📖 Description: {description}")
    print(f"🎬 Video: {video_path}")
    
    # Run complete analysis
    results = pipeline.process_video_complete(
        video_path=video_path,
        title=title,
        description=description,
        save_intermediate=True,
        output_dir="example_output"
    )
    
    if results:
        # Print summary
        pipeline.print_analysis_summary(results)
        print("✅ Analysis completed successfully!")
    else:
        print("❌ Analysis failed")

def example_batch_processing():
    """Example of processing multiple videos."""
    print("\n📚 Example 2: Batch Processing")
    print("="*40)
    
    # List of videos to process (replace with your video files)
    video_configs = [
        {
            "video": "lecture1.mp4",
            "title": "Python Basics",
            "description": "Introduction to Python programming language"
        },
        {
            "video": "lecture2.mp4", 
            "title": "Data Structures",
            "description": "Learn about lists, dictionaries, and sets in Python"
        },
        {
            "video": "lecture3.mp4",
            "title": "Functions and Modules",
            "description": "Creating reusable code with functions and modules"
        }
    ]
    
    pipeline = VideoAnalysisPipeline(whisper_model="base")
    
    if not pipeline.validate_setup():
        print("❌ Setup validation failed")
        return
    
    results_summary = []
    
    for i, config in enumerate(video_configs, 1):
        print(f"\n🎬 Processing video {i}/{len(video_configs)}: {config['video']}")
        
        if not os.path.exists(config["video"]):
            print(f"   ⚠️ Skipping - file not found: {config['video']}")
            continue
        
        results = pipeline.process_video_complete(
            video_path=config["video"],
            title=config["title"],
            description=config["description"],
            output_dir=f"batch_output/video_{i}"
        )
        
        if results:
            results_summary.append({
                "video": config["video"],
                "valid": results["analysis_summary"]["is_valid_content"],
                "length": results["analysis_summary"]["transcript_length"],
                "language": results["analysis_summary"]["detected_language"]
            })
            print(f"   ✅ Completed: {'VALID' if results['analysis_summary']['is_valid_content'] else 'INVALID'}")
        else:
            print(f"   ❌ Failed to process {config['video']}")
    
    # Print batch summary
    print("\n📊 BATCH PROCESSING SUMMARY")
    print("="*40)
    for result in results_summary:
        status = "✅ VALID" if result["valid"] else "❌ INVALID"
        print(f"{result['video']}: {status} ({result['length']} chars, {result['language']})")

def example_different_models():
    """Example showing different Whisper models."""
    print("\n📚 Example 3: Comparing Whisper Models")
    print("="*40)
    
    video_path = "sample_video.mp4"
    
    if not os.path.exists(video_path):
        print(f"📹 Video file not found: {video_path}")
        print("   This example requires a sample video file")
        return
    
    models_to_test = ["tiny", "base", "small"]
    title = "Sample Educational Content"
    description = "Sample video for testing different Whisper models"
    
    for model in models_to_test:
        print(f"\n🤖 Testing with {model} model...")
        
        pipeline = VideoAnalysisPipeline(whisper_model=model)
        
        if not pipeline.validate_setup():
            print(f"   ❌ Setup failed for {model} model")
            continue
        
        results = pipeline.process_video_complete(
            video_path=video_path,
            title=title,
            description=description,
            output_dir=f"model_comparison/{model}",
            save_intermediate=True
        )
        
        if results:
            extraction_time = results["transcript_extraction"]["extraction_time"]
            transcript_length = len(results["transcript_extraction"]["text"])
            is_valid = results["analysis_summary"]["is_valid_content"]
            
            print(f"   ⏱️ Time: {extraction_time:.1f}s")
            print(f"   📝 Length: {transcript_length} chars")
            print(f"   ✅ Valid: {is_valid}")
        else:
            print(f"   ❌ Failed with {model} model")

def example_individual_components():
    """Example using individual components separately."""
    print("\n📚 Example 4: Using Individual Components")
    print("="*40)
    
    from whisper_extractor import WhisperTranscriptExtractor
    from validation_bridge import ValidationBridge
    
    video_path = "demo_video.mp4"
    
    if not os.path.exists(video_path):
        print(f"📹 Video file not found: {video_path}")
        print("   This example requires a demo video file")
        return
    
    title = "Demo Educational Video"
    description = "Demonstration of individual component usage"
    
    # Step 1: Extract transcript
    print("📝 Step 1: Extracting transcript...")
    extractor = WhisperTranscriptExtractor(model_size="base")
    
    transcript_result = extractor.process_video(
        video_path=video_path,
        title=title,
        description=description
    )
    
    if not transcript_result:
        print("❌ Transcript extraction failed")
        return
    
    transcript_text = transcript_result["transcript"]["text"]
    print(f"✅ Extracted {len(transcript_text)} characters")
    
    # Step 2: Validate transcript
    print("\n🔍 Step 2: Validating transcript...")
    bridge = ValidationBridge()
    
    if not bridge.validate_setup():
        print("❌ Validation setup failed")
        return
    
    validation_result = bridge.validate_transcript(
        transcript=transcript_text,
        title=title,
        description=description
    )
    
    if validation_result:
        print("✅ Validation completed")
        bridge.print_validation_summary(validation_result)
    else:
        print("❌ Validation failed")

def main():
    """Run all examples."""
    print("🚀 Video Analysis Pipeline Examples")
    print("="*50)
    print("This script demonstrates various usage patterns.")
    print("Make sure you have video files in the current directory for testing.\n")
    
    # Show available models
    from whisper_extractor import WhisperTranscriptExtractor
    extractor = WhisperTranscriptExtractor()
    models_info = extractor.get_model_info()
    
    print("🤖 Available Whisper Models:")
    for model, info in models_info.items():
        print(f"   {model}: {info}")
    print()
    
    # Run examples
    try:
        example_basic_usage()
        example_batch_processing()
        example_different_models()
        example_individual_components()
        
        print("\n🎉 All examples completed!")
        print("\n📋 Next Steps:")
        print("1. Replace example video paths with your actual video files")
        print("2. Customize titles and descriptions for your content")
        print("3. Run the pipeline on your educational videos")
        print("4. Check the output directories for detailed results")
        
    except KeyboardInterrupt:
        print("\n⏹️ Examples interrupted by user")
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")

if __name__ == "__main__":
    main() 