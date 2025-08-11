#!/usr/bin/env python3
"""
Test Validation Function
=======================

This script tests the validate_content_consistency function to debug the [] issue.
"""

import asyncio
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from verification_server import validate_content_consistency

async def test_validation():
    """Test the validation function"""
    
    print("🧪 Testing Content Validation Function")
    print("=" * 40)
    
    # Test data
    title = "Chocolate Chip Cookie Recipe"
    description = "Step-by-step guide to baking delicious homemade chocolate chip cookies"
    transcript = "Today we're making chocolate chip cookies from scratch. You'll need flour, butter, sugar, eggs, vanilla, and chocolate chips. First, cream the butter and sugar together, then add eggs and vanilla. Mix in the dry ingredients and fold in the chocolate chips. Bake at 350 degrees for 10-12 minutes until golden brown."
    
    print(f"Title: {title}")
    print(f"Description: {description}")
    print(f"Transcript: {transcript[:100]}...")
    print()
    
    try:
        # Test the validation function
        result = await validate_content_consistency(title, description, transcript)
        
        print(f"✅ Validation result: {result}")
        print(f"✅ Result type: {type(result)}")
        print(f"✅ Is boolean: {isinstance(result, bool)}")
        
        if result is True:
            print("✅ Content is consistent")
        elif result is False:
            print("❌ Content is not consistent")
        else:
            print(f"⚠️ Unexpected result: {result}")
            
    except Exception as e:
        print(f"❌ Error during validation: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_validation()) 