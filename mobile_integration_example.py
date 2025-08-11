#!/usr/bin/env python3
"""
Mobile Integration Example
==========================

This example shows how to use the text_verifier module in a mobile application
or any other Python application.

Usage:
    python3 mobile_integration_example.py
"""

from text_verifier import verify_text_safety, verify_text_safety_simple

def example_mobile_integration():
    """Example of how to integrate text verification in a mobile app"""
    
    print("📱 Mobile App Integration Example")
    print("=" * 50)
    
    # Example 1: Simple verification (for quick checks)
    print("\n1️⃣ Simple Text Verification:")
    text1 = "This is a positive educational content about science."
    simple_result = verify_text_safety_simple(text1)
    print(f"Text: {text1}")
    print(f"Result: {simple_result['result']}")
    print(f"Confidence: {simple_result['confidence']}")
    print(f"Is Safe: {simple_result['is_safe']}")
    
    # Example 2: Comprehensive verification (for detailed analysis)
    print("\n2️⃣ Comprehensive Text Verification:")
    text2 = "I hate this stupid network and all the bozos who work there."
    comprehensive_result = verify_text_safety(text2, title="User Comment", description="Social media post")
    
    if comprehensive_result['status'] == 'success':
        print(f"Text: {text2}")
        print(f"Overall Result: {comprehensive_result['result']}")
        print(f"Confidence: {comprehensive_result['confidence']}")
        print(f"Risk Level: {comprehensive_result['analysis']['risk_level']}")
        print(f"Recommendation: {comprehensive_result['analysis']['recommendation']}")
        
        # Show probabilities
        print(f"Safe Probability: {comprehensive_result['analysis']['probabilities']['safe']}")
        print(f"Unsafe Probability: {comprehensive_result['analysis']['probabilities']['unsafe']}")
        
        # Show specific triggers if any
        if comprehensive_result['analysis']['specific_triggers']:
            print("\n🚨 Specific Triggers Found:")
            for trigger in comprehensive_result['analysis']['specific_triggers']:
                print(f"  • {trigger['category']}: '{trigger['text']}' - {trigger['description']}")
        
        # Show violation categories
        if comprehensive_result['analysis']['violation_categories']:
            print(f"\n⚠️ Violation Categories: {', '.join(comprehensive_result['analysis']['violation_categories'])}")
    
    # Example 3: Batch processing (for multiple texts)
    print("\n3️⃣ Batch Processing Example:")
    texts_to_check = [
        "Welcome to our educational platform!",
        "This content is absolutely terrible and worthless.",
        "Learn about amazing scientific discoveries.",
        "I hate all the idiots who disagree with me."
    ]
    
    for i, text in enumerate(texts_to_check, 1):
        result = verify_text_safety_simple(text)
        status_emoji = "✅" if result['is_safe'] else "❌"
        print(f"{status_emoji} Text {i}: {result['result']} (Confidence: {result['confidence']})")

def mobile_app_usage_example():
    """Example showing typical mobile app usage patterns"""
    
    print("\n📱 Typical Mobile App Usage:")
    print("=" * 40)
    
    # Simulate user input
    user_input = "This is a comment from a user"
    
    # Quick check before posting
    print("🔍 Quick Safety Check:")
    quick_result = verify_text_safety_simple(user_input)
    
    if quick_result['is_safe']:
        print("✅ Content appears safe - allowing post")
        # Allow user to post
    else:
        print("❌ Content flagged as unsafe - showing warning")
        # Show warning to user
        
        # Get detailed analysis for user feedback
        detailed_result = verify_text_safety(user_input)
        print(f"Risk Level: {detailed_result['analysis']['risk_level']}")
        print(f"Recommendation: {detailed_result['analysis']['recommendation']}")
        
        if detailed_result['analysis']['specific_triggers']:
            print("Issues found:")
            for trigger in detailed_result['analysis']['specific_triggers']:
                print(f"  • {trigger['text']} ({trigger['category']})")

def api_response_format():
    """Show the exact format of the API response for mobile apps"""
    
    print("\n📋 API Response Format for Mobile Apps:")
    print("=" * 50)
    
    sample_text = "This is a sample text for demonstration"
    result = verify_text_safety(sample_text, title="Sample Post", description="User-generated content")
    
    print("JSON Response Structure:")
    print("```json")
    import json
    print(json.dumps(result, indent=2))
    print("```")
    
    print("\nKey Fields for Mobile Display:")
    print(f"• result: {result['result']} (safe/not safe)")
    print(f"• confidence: {result['confidence']} (0.0-1.0)")
    print(f"• analysis.risk_level: {result['analysis']['risk_level']}")
    print(f"• analysis.recommendation: {result['analysis']['recommendation']}")
    print(f"• analysis.probabilities.safe: {result['analysis']['probabilities']['safe']}")
    print(f"• analysis.probabilities.unsafe: {result['analysis']['probabilities']['unsafe']}")
    
    if result['analysis']['specific_triggers']:
        print(f"• analysis.specific_triggers: {len(result['analysis']['specific_triggers'])} items")
        for trigger in result['analysis']['specific_triggers']:
            print(f"  - {trigger['text']} ({trigger['category']})")

if __name__ == "__main__":
    # Run all examples
    example_mobile_integration()
    mobile_app_usage_example()
    api_response_format()
    
    print("\n🎉 Integration Complete!")
    print("\nTo use in your mobile app:")
    print("1. Copy text_verifier.py to your project")
    print("2. Import: from text_verifier import verify_text_safety")
    print("3. Call: result = verify_text_safety('your text')")
    print("4. Display results in your mobile UI") 