#!/usr/bin/env python3
"""
Cloud-optimized startup script for Render deployment
==================================================

This script ensures the application starts in ONNX-only mode
for cloud deployment with memory constraints.
"""

import os
import sys

def main():
    # Set environment variables for cloud deployment
    os.environ["ONNX_ONLY_MODE"] = "true"
    os.environ["PYTHONUNBUFFERED"] = "1"
    
    # Import and run the app
    from app import create_app
    
    print("🌐 Starting Enhancement Pipeline in cloud mode...")
    print("📦 Using ONNX-only inference for memory optimization")
    
    # Create app in ONNX-only mode
    app = create_app(device="cpu", gpu_mode=False, onnx_only=True)
    
    # Get port from environment (Render sets this)
    port = int(os.getenv("PORT", 5000))
    
    print(f"🚀 Starting server on port {port}")
    app.run(host="0.0.0.0", port=port, debug=False)

if __name__ == "__main__":
    main()
