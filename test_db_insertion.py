#!/usr/bin/env python3
"""
Test Database Insertion
======================

This script tests the database insertion to see if boolean values are handled correctly.
"""

import sys
import os
from datetime import datetime

# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from verification_server import get_db_connection

def test_db_insertion():
    """Test database insertion with boolean values"""
    
    print("🧪 Testing Database Insertion")
    print("=" * 30)
    
    try:
        # Get database connection
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Test data
        test_data = {
            'title': 'Test Video',
            'video': 'test_video.mp4',
            'text_verification': 'safe',
            'visual_verification': 'Yes',
            'verification': 'Yes',
            'is_consistent': True,  # Boolean value
            'time': datetime.now(),
            'reasons': 'Test reasons'
        }
        
        print(f"📝 Inserting test data:")
        print(f"   is_consistent: {test_data['is_consistent']} (type: {type(test_data['is_consistent'])})")
        
        # Insert test record
        cursor.execute(
            """
            INSERT INTO uploads (title, video, text_verification, visual_verification, verification, is_consistent, time, reasons)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                test_data['title'],
                test_data['video'],
                test_data['text_verification'],
                test_data['visual_verification'],
                test_data['verification'],
                test_data['is_consistent'],
                test_data['time'],
                test_data['reasons']
            )
        )
        
        conn.commit()
        print("✅ Test record inserted successfully")
        
        # Query the inserted record
        cursor.execute(
            "SELECT title, is_consistent FROM uploads WHERE title = %s ORDER BY time DESC LIMIT 1",
            (test_data['title'],)
        )
        
        result = cursor.fetchone()
        if result:
            title, is_consistent = result
            print(f"📊 Retrieved record:")
            print(f"   title: {title}")
            print(f"   is_consistent: {is_consistent} (type: {type(is_consistent)})")
        else:
            print("❌ No record found")
            
        # Check database schema
        cursor.execute("""
            SELECT column_name, data_type, is_nullable 
            FROM information_schema.columns 
            WHERE table_name = 'uploads' AND column_name = 'is_consistent'
        """)
        
        schema_info = cursor.fetchone()
        if schema_info:
            column_name, data_type, is_nullable = schema_info
            print(f"📋 Database schema for is_consistent:")
            print(f"   column_name: {column_name}")
            print(f"   data_type: {data_type}")
            print(f"   is_nullable: {is_nullable}")
        else:
            print("❌ Column schema not found")
            
    except Exception as e:
        print(f"❌ Database error: {str(e)}")
        import traceback
        traceback.print_exc()
        
    finally:
        if cursor:
            cursor.close()
        if conn:
            conn.close()

if __name__ == "__main__":
    test_db_insertion() 