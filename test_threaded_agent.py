#!/usr/bin/env python3
"""
Test script for the optimized Threaded Agent System
Demonstrates the hybrid approach using threads for execution and agents for coordination
"""

import asyncio
import httpx
import time
from pathlib import Path

async def test_threaded_agent_system():
    """Test the threaded agent system with optimized dependency handling"""
    
    print("🧪 Testing Threaded Agent System (Optimized)")
    print("=" * 50)
    
    # Test file (you can replace with your own video file)
    test_video_path = "test.mp4"  # Replace with actual video file
    
    if not Path(test_video_path).exists():
        print(f"❌ Test video file not found: {test_video_path}")
        print("Please place a test video file in the current directory")
        return
    
    # Test data
    title = "Test Video Title"
    description = "This is a test video description for verification"
    
    print(f"📹 Test Video: {test_video_path}")
    print(f"📝 Title: {title}")
    print(f"📄 Description: {description}")
    print()
    
    # Test the threaded agent endpoint
    start_time = time.time()
    
    try:
        async with httpx.AsyncClient() as client:
            # Prepare form data
            with open(test_video_path, "rb") as video_file:
                files = {"file": (test_video_path, video_file, "video/mp4")}
                data = {
                    "title": title,
                    "description": description
                }
                
                print("🚀 Sending request to threaded agent system...")
                response = await client.post(
                    "http://localhost:5001/verify-threaded-agent",
                    files=files,
                    data=data,
                    timeout=300.0
                )
                
                if response.status_code == 200:
                    result = response.json()
                    end_time = time.time()
                    duration = end_time - start_time
                    
                    print("✅ Threaded Agent System Test Results:")
                    print(f"⏱️  Total Time: {duration:.2f} seconds")
                    print(f"📊 Execution Method: {result.get('execution_method', 'Unknown')}")
                    print(f"🔍 Text Safe: {result.get('text_safe', False)}")
                    print(f"🎯 Content Consistent: {result.get('content_consistent', False)}")
                    print(f"🛡️  Video Safety: {result.get('video_safety', 'Unknown')}")
                    print(f"📈 Video Similarity: {result.get('video_similarity', 0.0):.1f}%")
                    print(f"✅ Final Verification: {result.get('verification', 'Unknown')}")
                    
                    # Show agent reasoning if available
                    verification_results = result.get('verification_results', {})
                    agent_reasoning = verification_results.get('agent_reasoning', {})
                    
                    if agent_reasoning:
                        print("\n🤖 Agent Reasoning:")
                        print(f"   Execution Method: {agent_reasoning.get('execution_method', 'Unknown')}")
                        print(f"   Steps Completed: {agent_reasoning.get('steps_completed', 0)}")
                        print(f"   Coordination: {agent_reasoning.get('coordination', 'Unknown')}")
                        print(f"   Performance Optimization: {agent_reasoning.get('performance_optimization', 'Unknown')}")
                        print(f"   Threads Used: {agent_reasoning.get('threads_used', 0)}")
                        print(f"   Dependency Optimization: {agent_reasoning.get('dependency_optimization', 'Unknown')}")
                    
                    print(f"\n📝 Transcript Length: {len(result.get('transcription', ''))} characters")
                    print(f"📋 Reasons: {result.get('reasons', 'No reasons provided')}")
                    
                else:
                    print(f"❌ Error: {response.status_code}")
                    print(f"Response: {response.text}")
                    
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")

async def compare_performance():
    """Compare different verification methods"""
    
    print("\n📊 Performance Comparison")
    print("=" * 50)
    
    methods = [
        ("Sequential", "http://localhost:5002/transcribe"),
        ("Direct Parallel", "http://localhost:5001/transcribe-parallel"),
        ("Multiprocessing", "http://localhost:5001/verify-multiprocessing"),
        ("Threaded Agent", "http://localhost:5001/verify-threaded-agent")
    ]
    
    test_video_path = "test.mp4"
    
    if not Path(test_video_path).exists():
        print(f"❌ Test video file not found: {test_video_path}")
        return
    
    results = {}
    
    for method_name, endpoint in methods:
        print(f"\n🧪 Testing {method_name}...")
        
        try:
            start_time = time.time()
            
            async with httpx.AsyncClient() as client:
                with open(test_video_path, "rb") as video_file:
                    files = {"file": (test_video_path, video_file, "video/mp4")}
                    data = {
                        "title": "Performance Test",
                        "description": "Testing performance comparison"
                    }
                    
                    response = await client.post(
                        endpoint,
                        files=files,
                        data=data,
                        timeout=300.0
                    )
                    
                    if response.status_code == 200:
                        end_time = time.time()
                        duration = end_time - start_time
                        results[method_name] = duration
                        print(f"✅ {method_name}: {duration:.2f} seconds")
                    else:
                        print(f"❌ {method_name}: Failed (Status {response.status_code})")
                        
        except Exception as e:
            print(f"❌ {method_name}: Error - {str(e)}")
    
    # Show comparison
    if results:
        print("\n📈 Performance Summary:")
        print("-" * 30)
        sorted_results = sorted(results.items(), key=lambda x: x[1])
        
        for i, (method, duration) in enumerate(sorted_results):
            if i == 0:
                print(f"🥇 {method}: {duration:.2f}s (Fastest)")
            elif i == 1:
                print(f"🥈 {method}: {duration:.2f}s")
            elif i == 2:
                print(f"🥉 {method}: {duration:.2f}s")
            else:
                print(f"   {method}: {duration:.2f}s")
        
        fastest = sorted_results[0]
        slowest = sorted_results[-1]
        improvement = ((slowest[1] - fastest[1]) / slowest[1]) * 100
        print(f"\n🚀 {fastest[0]} is {improvement:.1f}% faster than {slowest[0]}")

if __name__ == "__main__":
    print("🧪 Threaded Agent System Test Suite")
    print("=" * 50)
    
    # Run tests
    asyncio.run(test_threaded_agent_system())
    asyncio.run(compare_performance())
    
    print("\n✅ Test suite completed!") 