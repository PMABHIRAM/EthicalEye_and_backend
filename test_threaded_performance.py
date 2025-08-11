#!/usr/bin/env python3
"""
Performance test for the optimized threaded agent system
Shows the difference between sequential and threaded execution
"""

import asyncio
import httpx
import time
from pathlib import Path

async def test_performance_comparison():
    """Compare performance between different approaches"""
    
    print("🧪 Threaded Agent Performance Test")
    print("=" * 50)
    
    # Test file
    test_video_path = "test.mp4"
    
    if not Path(test_video_path).exists():
        print(f"❌ Test video file not found: {test_video_path}")
        print("Please place a test video file in the current directory")
        return
    
    # Test data
    title = "Performance Test Video"
    description = "Testing the performance of threaded agent system"
    
    print(f"📹 Test Video: {test_video_path}")
    print(f"📝 Title: {title}")
    print(f"📄 Description: {description}")
    print()
    
    # Test different endpoints
    endpoints = [
        ("Sequential (Port 5002)", "http://localhost:5002/transcribe"),
        ("Threaded Agent (Port 5001)", "http://localhost:5001/verify-threaded-agent"),
        ("Multiprocessing (Port 5001)", "http://localhost:5001/verify-multiprocessing")
    ]
    
    results = {}
    
    for method_name, endpoint in endpoints:
        print(f"\n🧪 Testing {method_name}...")
        
        try:
            start_time = time.time()
            
            async with httpx.AsyncClient() as client:
                with open(test_video_path, "rb") as video_file:
                    files = {"file": (test_video_path, video_file, "video/mp4")}
                    data = {
                        "title": title,
                        "description": description
                    }
                    
                    print(f"   🚀 Sending request to {endpoint}...")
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
                        
                        result_data = response.json()
                        print(f"   ✅ {method_name}: {duration:.2f} seconds")
                        print(f"   📊 Execution Method: {result_data.get('execution_method', 'Unknown')}")
                        print(f"   ✅ Verification: {result_data.get('verification', 'Unknown')}")
                        
                        # Show thread info if available
                        verification_results = result_data.get('verification_results', {})
                        agent_reasoning = verification_results.get('agent_reasoning', {})
                        if agent_reasoning:
                            print(f"   🧵 Threads Used: {agent_reasoning.get('threads_used', 'Unknown')}")
                            print(f"   ⚡ Optimization: {agent_reasoning.get('performance_optimization', 'Unknown')}")
                    else:
                        print(f"   ❌ {method_name}: Failed (Status {response.status_code})")
                        
        except Exception as e:
            print(f"   ❌ {method_name}: Error - {str(e)}")
    
    # Show performance summary
    if results:
        print("\n📈 Performance Summary:")
        print("-" * 40)
        sorted_results = sorted(results.items(), key=lambda x: x[1])
        
        for i, (method, duration) in enumerate(sorted_results):
            if i == 0:
                print(f"🥇 {method}: {duration:.2f}s (Fastest)")
            elif i == 1:
                print(f"🥈 {method}: {duration:.2f}s")
            else:
                print(f"🥉 {method}: {duration:.2f}s")
        
        # Calculate improvements
        fastest = sorted_results[0]
        slowest = sorted_results[-1]
        improvement = ((slowest[1] - fastest[1]) / slowest[1]) * 100
        
        print(f"\n🚀 Performance Analysis:")
        print(f"   Fastest: {fastest[0]} ({fastest[1]:.2f}s)")
        print(f"   Slowest: {slowest[0]} ({slowest[1]:.2f}s)")
        print(f"   Improvement: {improvement:.1f}% faster")
        
        if "Threaded" in fastest[0]:
            print(f"   ✅ Threaded system is working optimally!")
        else:
            print(f"   ⚠️  Threaded system may need optimization")

async def test_threaded_agent_detailed():
    """Detailed test of the threaded agent system"""
    
    print("\n🔍 Detailed Threaded Agent Test")
    print("=" * 40)
    
    test_video_path = "test.mp4"
    
    if not Path(test_video_path).exists():
        print(f"❌ Test video file not found: {test_video_path}")
        return
    
    try:
        start_time = time.time()
        
        async with httpx.AsyncClient() as client:
            with open(test_video_path, "rb") as video_file:
                files = {"file": (test_video_path, video_file, "video/mp4")}
                data = {
                    "title": "Detailed Thread Test",
                    "description": "Testing thread execution details"
                }
                
                print("🚀 Testing threaded agent system...")
                response = await client.post(
                    "http://localhost:5001/verify-threaded-agent",
                    files=files,
                    data=data,
                    timeout=300.0
                )
                
                if response.status_code == 200:
                    end_time = time.time()
                    duration = end_time - start_time
                    result = response.json()
                    
                    print(f"✅ Threaded Agent Results:")
                    print(f"   ⏱️  Total Time: {duration:.2f} seconds")
                    print(f"   📊 Method: {result.get('execution_method', 'Unknown')}")
                    
                    # Show detailed thread information
                    verification_results = result.get('verification_results', {})
                    agent_reasoning = verification_results.get('agent_reasoning', {})
                    
                    if agent_reasoning:
                        print(f"\n🤖 Agent Coordination Details:")
                        print(f"   🧵 Threads Used: {agent_reasoning.get('threads_used', 'Unknown')}")
                        print(f"   ⚡ Optimization: {agent_reasoning.get('performance_optimization', 'Unknown')}")
                        print(f"   🔗 Dependencies: {agent_reasoning.get('dependency_optimization', 'Unknown')}")
                        print(f"   📋 Steps Completed: {agent_reasoning.get('steps_completed', 'Unknown')}")
                        print(f"   🧠 Coordination: {agent_reasoning.get('coordination', 'Unknown')}")
                    
                    # Show verification results
                    print(f"\n📋 Verification Results:")
                    print(f"   🔍 Text Safe: {result.get('text_safe', False)}")
                    print(f"   🎯 Content Consistent: {result.get('content_consistent', False)}")
                    print(f"   🛡️  Video Safety: {result.get('video_safety', 'Unknown')}")
                    print(f"   📈 Video Similarity: {result.get('video_similarity', 0.0):.1f}%")
                    print(f"   ✅ Final Verification: {result.get('verification', 'Unknown')}")
                    
                else:
                    print(f"❌ Error: {response.status_code}")
                    print(f"Response: {response.text}")
                    
    except Exception as e:
        print(f"❌ Detailed test failed: {str(e)}")

if __name__ == "__main__":
    print("🧪 Threaded Agent Performance Test Suite")
    print("=" * 60)
    
    # Run tests
    asyncio.run(test_performance_comparison())
    asyncio.run(test_threaded_agent_detailed())
    
    print("\n✅ Performance test suite completed!")
    print("\n💡 Key Points:")
    print("   • Threaded system should be faster than sequential")
    print("   • Uses shared thread pool for true parallel execution")
    print("   • Groups dependent tasks in same thread")
    print("   • Agent coordinates thread execution intelligently") 