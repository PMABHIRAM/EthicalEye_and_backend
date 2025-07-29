# 🚀 Postman Testing Guide - EthicalEye API

## **📋 Prerequisites**

1. **Start the Server:**
   ```bash
   python3 integrated_app.py
   ```

2. **Install Postman** (if not already installed)
3. **Import the Collection** (optional)

---

## **📥 Import Postman Collection**

1. Open Postman
2. Click "Import" button
3. Select the file: `EthicalEye_API.postman_collection.json`
4. Click "Import"

---

## **🧪 Testing Steps**

### **Step 1: Health Check Test**

1. **Open Postman**
2. **Create New Request:**
   - Method: `GET`
   - URL: `http://localhost:5000/health`

3. **Send Request:**
   - Click "Send"
   - Expected Response:
   ```json
   {
       "status": "running",
       "ethical_eye_loaded": true,
       "whisper_loaded": true,
       "whisper_available": true
   }
   ```

✅ **If successful:** Your server is running and models are loaded!

---

### **Step 2: Video Analysis Test**

1. **Create New Request:**
   - Method: `POST`
   - URL: `http://localhost:5000/api/analyze`

2. **Configure Body:**
   - Click "Body" tab
   - Select "form-data"
   - Add these fields:

   | Key | Type | Value |
   |-----|------|-------|
   | `video` | File | Select your video file |
   | `title` | Text | `Test Video Title` |
   | `description` | Text | `This is a test video for content safety analysis` |

3. **Send Request:**
   - Click "Send"
   - Wait for processing (30-90 seconds)

4. **Expected Response:**
   ```json
   {
       "status": "success",
       "result": "safe",
       "confidence": 0.945,
       "text_length": 395,
       "language": "en"
   }
   ```

---

## **📝 Test Cases**

### **Test Case 1: Safe Content**
- **Video:** Educational programming tutorial
- **Expected Result:** `"result": "safe"`
- **Confidence:** High (0.8-1.0)

### **Test Case 2: Unsafe Content**
- **Video:** Content with hate speech or offensive language
- **Expected Result:** `"result": "not safe"`
- **Confidence:** High (0.8-1.0)

### **Test Case 3: Neutral Content**
- **Video:** Weather report or daily activities
- **Expected Result:** `"result": "safe"`
- **Confidence:** Medium to High (0.6-0.9)

---

## **🔧 Troubleshooting**

### **Common Issues:**

#### **1. Connection Refused**
```
Error: connect ECONNREFUSED 127.0.0.1:5000
```
**Solution:** Make sure the server is running with `python3 integrated_app.py`

#### **2. File Upload Error**
```
Error: No video file provided
```
**Solution:** Make sure you've selected a video file in the form-data

#### **3. Processing Timeout**
```
Error: Request timeout
```
**Solution:** 
- Increase timeout in Postman settings
- Use smaller video files for testing
- Check server logs for errors

#### **4. Model Loading Error**
```
Error: EthicalEye model not loaded
```
**Solution:** Restart the server and wait for models to load

---

## **📊 Response Analysis**

### **Success Response Fields:**
- `status`: Always "success" for successful requests
- `result`: "safe" or "not safe"
- `confidence`: Confidence score (0.0-1.0)
- `text_length`: Number of characters in transcript
- `language`: Detected language code (e.g., "en", "es")

### **Error Response Fields:**
- `status`: Always "error" for failed requests
- `error`: Description of what went wrong

---

## **🎯 Advanced Testing**

### **Testing Different Video Formats:**
- MP4 files
- AVI files
- MOV files
- MKV files
- WebM files

### **Testing Different Languages:**
- English videos
- Spanish videos
- French videos
- Other supported languages

### **Testing Edge Cases:**
- Very short videos (< 10 seconds)
- Very long videos (> 10 minutes)
- Videos with no speech
- Videos with background music only

---

## **📱 Postman Environment Variables**

Create an environment in Postman with these variables:

| Variable | Initial Value | Current Value |
|----------|---------------|---------------|
| `base_url` | `http://localhost:5000` | `http://localhost:5000` |
| `api_endpoint` | `/api/analyze` | `/api/analyze` |
| `health_endpoint` | `/health` | `/health` |

Then use them in your requests:
- URL: `{{base_url}}{{api_endpoint}}`
- Health Check: `{{base_url}}{{health_endpoint}}`

---

## **🔍 Monitoring Requests**

### **In Postman:**
1. Check the "Console" tab for detailed logs
2. Monitor "Response Time" in the response section
3. Check "Status Code" (should be 200 for success)

### **In Server Terminal:**
Watch for these log messages:
- `"POST /api/analyze HTTP/1.1" 200` (success)
- `"POST /api/analyze HTTP/1.1" 400` (bad request)
- `"POST /api/analyze HTTP/1.1" 500` (server error)

---

## **✅ Success Checklist**

- [ ] Health check returns `"status": "running"`
- [ ] Video analysis accepts file upload
- [ ] Response contains `"result": "safe"` or `"result": "not safe"`
- [ ] Confidence score is between 0.0 and 1.0
- [ ] Text length and language are included in response
- [ ] Processing time is reasonable (30-90 seconds)

---

## **🚀 Next Steps**

1. **Test with real videos** from your collection
2. **Integrate with your application** using the API
3. **Monitor performance** and response times
4. **Scale up** for production use

Happy testing! 🎉 