#!/usr/bin/env python3
"""
Test script to verify Ollama tool calling works with Qwen-Agent.
This addresses issue #797.

Requirements:
- Ollama running locally with qwen2.5 model
- qwen-agent installed

Usage:
    python test_ollama_tool_call.py
"""

import json
from qwen_agent.agents import Assistant
from qwen_agent.llm.schema import Message

# Mock tool for testing
def get_weather(city: str) -> str:
    """Get weather for a city"""
    return f"Weather in {city}: Sunny, 25°C"

# LLM configuration for Ollama
llm_cfg = {
    'model': 'qwen2.5:7b',  # Or your Ollama model
    'model_server': 'http://localhost:11434/v1',  # Ollama OpenAI-compatible endpoint
    'api_key': 'EMPTY',  # Ollama doesn't need API key
}

# Define tools
tools = [
    {
        'type': 'function',
        'function': {
            'name': 'get_weather',
            'description': 'Get current weather for a city',
            'parameters': {
                'type': 'object',
                'properties': {
                    'city': {
                        'type': 'string',
                        'description': 'City name',
                    }
                },
                'required': ['city'],
            },
        },
    }
]

def test_stream_mode():
    """Test tool calling in stream mode"""
    print("=" * 60)
    print("Testing STREAM mode tool calling with Ollama")
    print("=" * 60)
    
    bot = Assistant(
        llm=llm_cfg,
        name='Weather Bot',
        description='A bot that can check weather',
        function_list=['get_weather'],
    )
    
    messages = [Message(role='user', content='What is the weather in Beijing?')]
    
    try:
        responses = list(bot.run(messages=messages))
        print(f"✅ Stream mode returned {len(responses)} responses")
        
        for i, resp in enumerate(responses):
            if resp:
                for msg in resp:
                    if msg.function_call:
                        print(f"   Tool call detected: {msg.function_call.name}")
                        print(f"   Arguments: {msg.function_call.arguments}")
                        return True
        
        print("❌ No tool calls detected in stream mode")
        return False
    except Exception as e:
        print(f"❌ Stream mode failed: {e}")
        return False

def test_no_stream_mode():
    """Test tool calling in non-stream mode"""
    print("\n" + "=" * 60)
    print("Testing NON-STREAM mode tool calling with Ollama")
    print("=" * 60)
    
    bot = Assistant(
        llm=llm_cfg,
        name='Weather Bot',
        description='A bot that can check weather',
        function_list=['get_weather'],
    )
    
    # Force non-stream mode
    bot.llm.generate_cfg['stream'] = False
    
    messages = [Message(role='user', content='What is the weather in Shanghai?')]
    
    try:
        responses = list(bot.run(messages=messages))
        print(f"✅ Non-stream mode returned {len(responses)} responses")
        
        for i, resp in enumerate(responses):
            if resp:
                for msg in resp:
                    if msg.function_call:
                        print(f"   Tool call detected: {msg.function_call.name}")
                        print(f"   Arguments: {msg.function_call.arguments}")
                        return True
        
        print("❌ No tool calls detected in non-stream mode")
        return False
    except Exception as e:
        print(f"❌ Non-stream mode failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    print("Qwen-Agent Ollama Tool Calling Test")
    print("Issue: #797 - Ollama models not calling tools")
    print()
    
    stream_ok = test_stream_mode()
    no_stream_ok = test_no_stream_mode()
    
    print("\n" + "=" * 60)
    print("RESULTS:")
    print(f"  Stream mode:     {'✅ PASS' if stream_ok else '❌ FAIL'}")
    print(f"  Non-stream mode: {'✅ PASS' if no_stream_ok else '❌ FAIL'}")
    print("=" * 60)
    
    if stream_ok and no_stream_ok:
        print("\n🎉 Issue #797 FIXED! Ollama tool calling works in both modes.")
        exit(0)
    else:
        print("\n⚠️  Issue #797 NOT fully fixed. Check logs above.")
        exit(1)
