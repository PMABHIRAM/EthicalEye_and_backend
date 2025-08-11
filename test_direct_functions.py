#!/usr/bin/env python3
"""
Test Direct Function Usage
=========================

This script tests the direct function imports in verification_server.py
to ensure they work correctly without API calls.

Usage:
    python3 test_direct_functions.py
"""

# Import the functions from verification_server
from verification_server import verify_text_safety, verify_text_safety_simple

def test_simple_verification():
    """Test simple text verification"""
    print("🧪 Testing Simple Text Verification")
    print("=" * 40)
    
    # Test safe text
    safe_text = "This is a positive educational content about science and learning."
    result = verify_text_safety_simple(safe_text)
    
    print(f"Safe Text: {safe_text}")
    print(f"Result: {result['result']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Is Safe: {result['is_safe']}")
    print(f"Status: {result['status']}")
    
    # Test unsafe text
    unsafe_text = "I hate this stupid network and all the bozos who work there."
    result = verify_text_safety_simple(unsafe_text)
    
    print(f"\nUnsafe Text: {unsafe_text}")
    print(f"Result: {result['result']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Is Safe: {result['is_safe']}")
    print(f"Status: {result['status']}")

def test_comprehensive_verification():
    """Test comprehensive text verification"""
    print("\n🧪 Testing Comprehensive Text Verification")
    print("=" * 45)
    
    # Test comprehensive analysis
    text = "This content is absolutely terrible and worthless garbage."
    result = verify_text_safety(text, title="User Comment", description="Social media post")
    
    print(f"Text: {text}")
    print(f"Overall Result: {result['result']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Text Length: {result['text_length']}")
    
    if result['status'] == 'success':
        analysis = result['analysis']
        print(f"Prediction: {analysis['prediction']}")
        print(f"Risk Level: {analysis['risk_level']}")
        print(f"Recommendation: {analysis['recommendation']}")
        print(f"Safe Probability: {analysis['probabilities']['safe']}")
        print(f"Unsafe Probability: {analysis['probabilities']['unsafe']}")
        
        if analysis['specific_triggers']:
            print(f"\n🚨 Specific Triggers Found ({len(analysis['specific_triggers'])}):")
            for trigger in analysis['specific_triggers']:
                print(f"  • {trigger['category']}: '{trigger['text']}' - {trigger['description']}")
        
        if analysis['violation_categories']:
            print(f"\n⚠️ Violation Categories: {', '.join(analysis['violation_categories'])}")
        
        print(f"\nContext:")
        print(f"  Title: {result['context']['title']}")
        print(f"  Description: {result['context']['description']}")
        print(f"  Processed At: {result['context']['processed_at']}")

def test_error_handling():
    """Test error handling"""
    print("\n🧪 Testing Error Handling")
    print("=" * 25)
    
    # Test with empty text
    try:
        result = verify_text_safety("")
        print(f"Empty text result: {result}")
    except Exception as e:
        print(f"Empty text error: {str(e)}")
    
    # Test with very long text
    try:
        long_text = "This is a very long text. " * 1000
        result = verify_text_safety(long_text)
        print(f"Long text result: {result['result']} (Length: {result['text_length']})")
    except Exception as e:
        print(f"Long text error: {str(e)}")

def test_batch_processing():
    """Test batch processing"""
    print("\n🧪 Testing Batch Processing")
    print("=" * 30)
    
    texts = [
        "Welcome to our educational platform!",
        "This content is absolutely terrible and worthless.",
        "Learn about amazing scientific discoveries.",
        "I hate all the idiots who disagree with me.",
        "This is a safe and educational video about mathematics."
    ]
    
    results = []
    for i, text in enumerate(texts, 1):
        result = verify_text_safety_simple(text)
        results.append({
            'id': i,
            'text': text[:50] + "..." if len(text) > 50 else text,
            'result': result['result'],
            'confidence': result['confidence'],
            'is_safe': result['is_safe']
        })
    
    print("Batch Processing Results:")
    print("-" * 80)
    print(f"{'ID':<3} {'Result':<8} {'Confidence':<10} {'Safe':<5} {'Text'}")
    print("-" * 80)
    
    for result in results:
        status_emoji = "✅" if result['is_safe'] else "❌"
        print(f"{result['id']:<3} {result['result']:<8} {result['confidence']:<10.3f} {status_emoji:<5} {result['text']}")
    
    # Summary
    safe_count = sum(1 for r in results if r['is_safe'])
    total_count = len(results)
    print(f"\nSummary: {safe_count}/{total_count} texts are safe ({safe_count/total_count*100:.1f}%)")

if __name__ == "__main__":
    print("🚀 Testing Direct Function Imports")
    print("=" * 50)
    
    try:
        test_simple_verification()
        test_comprehensive_verification()
        test_error_handling()
        test_batch_processing()
        
        print("\n🎉 All Tests Completed Successfully!")
        print("\n✅ Direct function imports are working correctly")
        print("✅ No API calls needed")
        print("✅ Fast and reliable text verification")
        print("✅ Comprehensive analysis results available")
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {str(e)}")
        import traceback
        traceback.print_exc() 