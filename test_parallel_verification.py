#!/usr/bin/env python3
"""
Test script to demonstrate parallel verification using LangChain agents
Compares performance between sequential and parallel execution
"""

import asyncio
import time
import httpx
from datetime import datetime

async def test_sequential_verification():
    """Test the original sequential verification endpoint"""
    print("🔄 Testing Sequential Verification...")
    start_time = time.time()
    
    try:
        async with httpx.AsyncClient() as client:
            # Test with a sample video file
            with open("test_video.mp4", "rb") as video_file:
                files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                data = {
                    "title": "Test Video Title",
                    "description": "Test video description for verification"
                }
                
                response = await client.post(
                    "http://localhost:5000/transcribe",
                    files=files,
                    data=data,
                    timeout=600.0  # 10 minutes timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    end_time = time.time()
                    duration = end_time - start_time
                    
                    print(f"✅ Sequential verification completed in {duration:.2f} seconds")
                    print(f"📊 Results: {result.get('verification', 'Unknown')}")
                    return duration, result
                else:
                    print(f"❌ Sequential verification failed: {response.status_code}")
                    return None, None
                    
    except Exception as e:
        print(f"❌ Sequential verification error: {str(e)}")
        return None, None

async def test_parallel_verification_direct():
    """Test the direct parallel verification endpoint"""
    print("⚡ Testing Direct Parallel Verification...")
    start_time = time.time()
    
    try:
        async with httpx.AsyncClient() as client:
            # Test with a sample video file
            with open("test_video.mp4", "rb") as video_file:
                files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                data = {
                    "title": "Test Video Title",
                    "description": "Test video description for verification",
                    "use_agent": False  # Use direct parallel execution
                }
                
                response = await client.post(
                    "http://localhost:5001/transcribe-parallel",
                    files=files,
                    data=data,
                    timeout=600.0  # 10 minutes timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    end_time = time.time()
                    duration = end_time - start_time
                    
                    print(f"✅ Direct parallel verification completed in {duration:.2f} seconds")
                    print(f"📊 Results: {result.get('verification', 'Unknown')}")
                    return duration, result
                else:
                    print(f"❌ Direct parallel verification failed: {response.status_code}")
                    return None, None
                    
    except Exception as e:
        print(f"❌ Direct parallel verification error: {str(e)}")
        return None, None

async def test_parallel_verification_agent():
    """Test the LangChain agent parallel verification endpoint"""
    print("🤖 Testing LangChain Agent Parallel Verification...")
    start_time = time.time()
    
    try:
        async with httpx.AsyncClient() as client:
            # Test with a sample video file
            with open("test_video.mp4", "rb") as video_file:
                files = {"file": ("test_video.mp4", video_file, "video/mp4")}
                data = {
                    "title": "Test Video Title",
                    "description": "Test video description for verification",
                    "use_agent": True  # Use LangChain agent
                }
                
                response = await client.post(
                    "http://localhost:5001/transcribe-parallel",
                    files=files,
                    data=data,
                    timeout=600.0  # 10 minutes timeout
                )
                
                if response.status_code == 200:
                    result = response.json()
                    end_time = time.time()
                    duration = end_time - start_time
                    
                    print(f"✅ LangChain agent verification completed in {duration:.2f} seconds")
                    print(f"📊 Results: {result.get('verification', 'Unknown')}")
                    return duration, result
                else:
                    print(f"❌ LangChain agent verification failed: {response.status_code}")
                    return None, None
                    
    except Exception as e:
        print(f"❌ LangChain agent verification error: {str(e)}")
        return None, None

async def test_health_endpoints():
    """Test health endpoints for both servers"""
    print("🏥 Testing Health Endpoints...")
    
    try:
        async with httpx.AsyncClient() as client:
            # Test original server
            response = await client.get("http://localhost:5000/health")
            if response.status_code == 200:
                print("✅ Original server (port 5000) is healthy")
            else:
                print(f"❌ Original server health check failed: {response.status_code}")
            
            # Test parallel server
            response = await client.get("http://localhost:5001/health")
            if response.status_code == 200:
                print("✅ Parallel server (port 5001) is healthy")
            else:
                print(f"❌ Parallel server health check failed: {response.status_code}")
                
    except Exception as e:
        print(f"❌ Health check error: {str(e)}")

async def main():
    """Main test function"""
    print("🚀 Starting Parallel Verification Performance Test")
    print("=" * 60)
    
    # Test health endpoints first
    await test_health_endpoints()
    print()
    
    # Run performance tests
    results = {}
    
    # Test sequential verification
    seq_duration, seq_result = await test_sequential_verification()
    if seq_duration:
        results['sequential'] = seq_duration
    print()
    
    # Test direct parallel verification
    direct_duration, direct_result = await test_parallel_verification_direct()
    if direct_duration:
        results['direct_parallel'] = direct_duration
    print()
    
    # Test LangChain agent verification
    agent_duration, agent_result = await test_parallel_verification_agent()
    if agent_duration:
        results['agent_parallel'] = agent_duration
    print()
    
    # Performance comparison
    print("📈 Performance Comparison")
    print("=" * 60)
    
    if results:
        baseline = results.get('sequential', 0)
        for method, duration in results.items():
            if baseline > 0:
                speedup = baseline / duration
                improvement = ((baseline - duration) / baseline) * 100
                print(f"{method.replace('_', ' ').title()}: {duration:.2f}s (Speedup: {speedup:.2f}x, Improvement: {improvement:.1f}%)")
            else:
                print(f"{method.replace('_', ' ').title()}: {duration:.2f}s")
    else:
        print("❌ No successful tests to compare")
    
    print("\n🎯 Summary")
    print("=" * 60)
    print("• Sequential: Runs all verifications one after another")
    print("• Direct Parallel: Uses asyncio.gather() for concurrent execution")
    print("• Agent Parallel: Uses LangChain agent for intelligent parallel execution")
    print("\n💡 Expected improvements:")
    print("• Direct Parallel: 30-50% faster than sequential")
    print("• Agent Parallel: 40-60% faster than sequential (with intelligent task management)")

if __name__ == "__main__":
    asyncio.run(main()) 