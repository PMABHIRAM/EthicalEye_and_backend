#!/usr/bin/env python3
"""
Validation Bridge
================

This script bridges the Python Whisper transcript extraction with the Node.js
text validation system. It takes Whisper output and sends it to the validation
system for analysis.

Author: AI Assistant
"""

import json
import subprocess
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

class ValidationBridge:
    def __init__(self, text_validation_path="../"):
        """
        Initialize the validation bridge.
        
        Args:
            text_validation_path (str): Path to the text validation directory
        """
        self.text_validation_path = Path(text_validation_path).resolve()
        self.validator_script = self.text_validation_path / "textValidatorSimple.js"
        
    def validate_setup(self):
        """Validate that the text validation system is available."""
        try:
            # Check if text validation directory exists
            if not self.text_validation_path.exists():
                print(f"❌ Text validation directory not found: {self.text_validation_path}")
                return False
            
            # Check if validator script exists
            if not self.validator_script.exists():
                print(f"❌ Validator script not found: {self.validator_script}")
                return False
            
            # Check if Node.js is available
            result = subprocess.run(['node', '--version'], capture_output=True, text=True)
            if result.returncode != 0:
                print("❌ Node.js not found. Please install Node.js.")
                return False
            
            print(f"✅ Text validation system found: {self.text_validation_path}")
            print(f"✅ Node.js version: {result.stdout.strip()}")
            return True
            
        except Exception as e:
            print(f"❌ Error validating setup: {str(e)}")
            return False
    
    def create_node_validator(self):
        """Create a Node.js script for validation."""
        validator_code = '''
const SimpleTextValidator = require('./textValidatorSimple');

async function validateFromCommand(transcript, metadata) {
    try {
        const validator = new SimpleTextValidator();
        await validator.initialize();
        
        const result = await validator.validateTranscript(transcript, metadata);
        
        // Output result as JSON
        console.log(JSON.stringify(result, null, 2));
        
    } catch (error) {
        console.error('Validation error:', error.message);
        process.exit(1);
    }
}

// Get arguments from command line
const args = process.argv.slice(2);
if (args.length < 3) {
    console.error('Usage: node validator_cli.js <transcript> <title> <description>');
    process.exit(1);
}

const transcript = args[0];
const title = args[1]; 
const description = args[2];

const metadata = { name: title, description: description };

validateFromCommand(transcript, metadata);
'''
        
        cli_script_path = self.text_validation_path / "validator_cli.js"
        
        try:
            with open(cli_script_path, 'w', encoding='utf-8') as f:
                f.write(validator_code)
            print(f"✅ Created CLI validator: {cli_script_path}")
            return cli_script_path
        except Exception as e:
            print(f"❌ Error creating CLI validator: {str(e)}")
            return None
    
    def validate_transcript(self, transcript, title, description):
        """
        Send transcript to Node.js validation system.
        
        Args:
            transcript (str): The transcript text
            title (str): Video/course title
            description (str): Video/course description
            
        Returns:
            dict: Validation result or None if failed
        """
        try:
            # Create CLI validator if it doesn't exist
            cli_script = self.text_validation_path / "validator_cli.js"
            if not cli_script.exists():
                cli_script = self.create_node_validator()
                if cli_script is None:
                    return None
            
            print(f"🔍 Validating transcript with text validation system...")
            
            # Prepare command
            cmd = [
                'node',
                str(cli_script),
                transcript,
                title,
                description
            ]
            
            # Run validation
            result = subprocess.run(
                cmd,
                cwd=str(self.text_validation_path),
                capture_output=True,
                text=True,
                timeout=120  # 2 minute timeout
            )
            
            if result.returncode != 0:
                print(f"❌ Validation failed: {result.stderr}")
                return None
            
            # Extract JSON from output (it's at the end after all the logs)
            output = result.stdout.strip()
            
            # Find the JSON object by looking for balanced braces
            lines = output.split('\n')
            json_lines = []
            brace_count = 0
            json_started = False
            
            for line in lines:
                if not json_started and line.strip().startswith('{'):
                    json_started = True
                
                if json_started:
                    json_lines.append(line)
                    brace_count += line.count('{') - line.count('}')
                    
                    # If braces are balanced, we've captured the complete JSON
                    if brace_count == 0:
                        break
            
            if not json_lines:
                print(f"❌ No JSON found in output")
                return None
            
            json_output = '\n'.join(json_lines)
            validation_result = json.loads(json_output)
            print(f"✅ Validation completed successfully")
            
            return validation_result
            
        except subprocess.TimeoutExpired:
            print("❌ Validation timed out")
            return None
        except json.JSONDecodeError as e:
            print(f"❌ Error parsing validation result: {str(e)}")
            return None
        except Exception as e:
            print(f"❌ Error during validation: {str(e)}")
            return None
    
    def process_whisper_output(self, whisper_json_path):
        """
        Process Whisper JSON output and validate transcript.
        
        Args:
            whisper_json_path (str): Path to Whisper JSON output file
            
        Returns:
            dict: Combined result with Whisper data and validation
        """
        try:
            # Load Whisper output
            with open(whisper_json_path, 'r', encoding='utf-8') as f:
                whisper_data = json.load(f)
            
            # Extract required information
            transcript = whisper_data['transcript']['text']
            title = whisper_data['metadata']['name']
            description = whisper_data['metadata']['description']
            
            print(f"📄 Processing: {title}")
            print(f"📝 Transcript length: {len(transcript)} characters")
            
            # Validate transcript
            validation_result = self.validate_transcript(transcript, title, description)
            
            if validation_result is None:
                return None
            
            # Combine results
            combined_result = {
                'whisper_data': whisper_data,
                'validation_result': validation_result,
                'processing_info': {
                    'processed_at': datetime.now().isoformat(),
                    'bridge_version': '1.0.0'
                }
            }
            
            return combined_result
            
        except FileNotFoundError:
            print(f"❌ Whisper output file not found: {whisper_json_path}")
            return None
        except KeyError as e:
            print(f"❌ Missing required field in Whisper output: {str(e)}")
            return None
        except Exception as e:
            print(f"❌ Error processing Whisper output: {str(e)}")
            return None
    
    def save_results(self, results, output_path):
        """
        Save combined results to JSON file.
        
        Args:
            results (dict): Combined results
            output_path (str): Output file path
            
        Returns:
            bool: Success status
        """
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            
            print(f"💾 Results saved to: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Error saving results: {str(e)}")
            return False
    
    def print_validation_summary(self, validation_result):
        """Print a summary of validation results."""
        print("\n" + "="*60)
        print("📊 VALIDATION SUMMARY")
        print("="*60)
        
        overall = validation_result.get('overall', {})
        print(f"\n🎯 OVERALL: {overall.get('isValid', False) and '✅ VALID' or '❌ INVALID'}")
        print(f"📝 Summary: {overall.get('summary', 'N/A')}")
        
        # Individual checks
        checks = [
            ('relatedness', '🔗 Metadata Related'),
            ('educational', '📚 Educational Content'),
            ('relevance', '🎯 Topic Relevant'),
            ('safety', '🛡️ Safe for Work')
        ]
        
        print("\n📋 DETAILED RESULTS:")
        for key, label in checks:
            check_result = validation_result.get(key, {})
            is_valid = check_result.get('isRelated' if key == 'relatedness' else 
                                      'isEducational' if key == 'educational' else
                                      'isRelevant' if key == 'relevance' else 'isSafe', False)
            
            score = check_result.get('similarity' if key == 'relatedness' else 'combinedScore', 0)
            status = '✅ PASS' if is_valid else '❌ FAIL'
            print(f"   {label}: {status} ({score:.4f})")
        
        print("="*60)

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Bridge Whisper transcript to text validation system',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python validation_bridge.py --whisper-output transcript_video_20241222_123456.json
  python validation_bridge.py --transcript "Hello world" --title "Test" --description "Test video"
        """
    )
    
    # Input options
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--whisper-output', help='Path to Whisper JSON output file')
    group.add_argument('--transcript', help='Direct transcript text input')
    
    # Direct input options (required with --transcript)
    parser.add_argument('--title', help='Video/course title (required with --transcript)')
    parser.add_argument('--description', help='Video/course description (required with --transcript)')
    
    # Output options
    parser.add_argument('--output', help='Output JSON file path (default: auto-generated)')
    parser.add_argument('--text-validation-path', default='../',
                       help='Path to text validation directory (default: ../)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.transcript and (not args.title or not args.description):
        parser.error("--title and --description are required when using --transcript")
    
    # Initialize bridge
    bridge = ValidationBridge(args.text_validation_path)
    
    # Validate setup
    if not bridge.validate_setup():
        print("❌ Setup validation failed")
        sys.exit(1)
    
    print("🌉 Validation Bridge initialized successfully\n")
    
    # Process input
    if args.whisper_output:
        # Process Whisper JSON output
        results = bridge.process_whisper_output(args.whisper_output)
        
        if results is None:
            print("❌ Failed to process Whisper output")
            sys.exit(1)
        
        # Generate output filename
        if args.output is None:
            base_name = Path(args.whisper_output).stem
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.output = f"validation_results_{base_name}_{timestamp}.json"
        
    else:
        # Direct transcript input
        validation_result = bridge.validate_transcript(args.transcript, args.title, args.description)
        
        if validation_result is None:
            print("❌ Failed to validate transcript")
            sys.exit(1)
        
        results = {
            'validation_result': validation_result,
            'input_data': {
                'transcript': args.transcript,
                'title': args.title,
                'description': args.description
            },
            'processing_info': {
                'processed_at': datetime.now().isoformat(),
                'bridge_version': '1.0.0',
                'input_method': 'direct'
            }
        }
        
        # Generate output filename
        if args.output is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            args.output = f"validation_results_direct_{timestamp}.json"
    
    # Save results
    if bridge.save_results(results, args.output):
        # Print summary
        bridge.print_validation_summary(results['validation_result'])
        
        print(f"\n🎉 Processing completed successfully!")
        print(f"💾 Full results saved to: {args.output}")
        
    else:
        print("❌ Failed to save results")
        sys.exit(1)

if __name__ == "__main__":
    main() 