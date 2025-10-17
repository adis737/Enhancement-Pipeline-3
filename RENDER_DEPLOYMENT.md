# Render Deployment Guide

This guide explains how to deploy the Enhancement Pipeline on Render with memory-optimized ONNX-only mode.

## 🚀 Quick Deployment

### 1. Prerequisites
- Render account (free tier available)
- GitHub repository with your code
- ONNX model file (`UDnet_dynamic.onnx`)

### 2. Deployment Steps

#### Option A: Using Render Dashboard
1. Connect your GitHub repository to Render
2. Create a new Web Service
3. Use these settings:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python start_cloud.py`
   - **Environment**: `Python 3`
   - **Plan**: `Free` (or higher for better performance)

#### Option B: Using render.yaml
1. Push your code with `render.yaml` to GitHub
2. Connect repository to Render
3. Render will automatically detect and deploy using the configuration

### 3. Environment Variables
Set these in Render dashboard:
- `ONNX_ONLY_MODE=true` (enables memory-optimized mode)
- `PORT=10000` (Render sets this automatically)

## 📦 Memory Optimizations

### What's Optimized for Cloud:
- **ONNX-only inference**: No PyTorch model loading (saves ~500MB RAM)
- **Reduced image sizes**: Max 512px for processing, 256px for metrics
- **Lower video FPS**: 10 FPS instead of 15 FPS
- **Aggressive garbage collection**: Memory cleanup after each operation
- **CPU-only processing**: No GPU memory usage

### Memory Usage:
- **Base app**: ~100MB
- **ONNX model**: ~50MB
- **Processing buffer**: ~50MB
- **Total**: ~200MB (well within free tier limits)

## 🔧 Configuration Files

### render.yaml
```yaml
services:
  - type: web
    name: enhancement-pipeline
    env: python
    plan: free
    buildCommand: pip install -r requirements.txt
    startCommand: python start_cloud.py
    envVars:
      - key: ONNX_ONLY_MODE
        value: true
```

### requirements.txt (Cloud Optimized)
```
numpy>=1.21.0
Pillow>=8.0.0
scikit-image>=0.17.0
opencv-python>=4.5.0
scipy>=1.5.0
Flask>=3.0.0
onnxruntime>=1.12.0
```

## 📊 Performance Expectations

### Free Tier Limitations:
- **Memory**: 512MB RAM
- **CPU**: Shared resources
- **Processing time**: 2-5 seconds per image
- **Video**: Limited to short clips (< 30 seconds)

### Recommended Settings:
- **Image size**: 512x512 or smaller
- **Video length**: < 10 seconds
- **Concurrent users**: 1-2 users

## 🛠️ Troubleshooting

### Common Issues:

1. **Out of Memory Error**
   - Reduce image/video size
   - Use smaller max_side values
   - Check memory usage in Render logs

2. **Slow Processing**
   - Normal for free tier
   - Consider upgrading to paid plan
   - Optimize input image sizes

3. **ONNX Model Not Found**
   - Ensure `UDnet_dynamic.onnx` is in root directory
   - Check file permissions
   - Verify model file size (~50MB)

### Debug Commands:
```bash
# Check memory usage
free -h

# Check ONNX model
ls -la UDnet_dynamic.onnx

# Test ONNX runtime
python -c "import onnxruntime; print('ONNX Runtime available')"
```

## 🚀 Production Deployment

### For Better Performance:
1. **Upgrade to Starter Plan** ($7/month)
   - 512MB RAM → 1GB RAM
   - Better CPU performance
   - Faster processing times

2. **Optimize Further**:
   - Use smaller ONNX model (quantized)
   - Implement request queuing
   - Add caching for repeated requests

3. **Monitor Performance**:
   - Use Render's built-in monitoring
   - Set up alerts for memory usage
   - Track processing times

## 📝 Notes

- The app automatically detects cloud deployment mode
- All processing uses ONNX model for memory efficiency
- Video processing is limited to prevent memory issues
- Static files are served from Render's CDN

## 🎯 Success Metrics

Your deployment is successful when:
- ✅ App starts without memory errors
- ✅ Image enhancement works (2-5 second processing)
- ✅ Video enhancement works (limited to short clips)
- ✅ Memory usage stays under 400MB
- ✅ No PyTorch dependencies loaded

---

**Ready for cloud deployment! 🌐**
