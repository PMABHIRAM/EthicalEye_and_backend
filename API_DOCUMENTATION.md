# API Documentation - EthicalEye Content Safety Analyzer

## Base URL
```
http://localhost:5000
```

## Endpoints

### 1. Video Analysis API (Whisper + EthicalEye)
**Endpoint:** `POST /api/analyze`

**Description:** Analyze video content by extracting transcript with Whisper and analyzing with EthicalEye.

**Request Body (multipart/form-data):**
```
video: [video file]
title: "Video title"
description: "Video description"
```

**Response (JSON):**
```json
{
    "status": "success",
    "result": "safe",
    "confidence": 0.945,
    "text_length": 395,
    "language": "en"
}
```

**Example using curl:**
```bash
curl -X POST http://localhost:5000/api/analyze \
  -F "video=@your_video.mp4" \
  -F "title=My Video Title" \
  -F "description=This video explains programming concepts"
```

**Example using Python:**
```python
import requests

url = "http://localhost:5000/api/analyze"
files = {
    'video': open('your_video.mp4', 'rb')
}
data = {
    'title': 'My Video Title',
    'description': 'This video explains programming concepts'
}

response = requests.post(url, files=files, data=data)
result = response.json()
print(f"Result: {result['result']}")
print(f"Confidence: {result['confidence']}")
print(f"Text Length: {result['text_length']} characters")
print(f"Language: {result['language']}")
```

---

### 2. Video Analysis API
**Endpoint:** `POST /api/analyze-video`

**Description:** Analyze video content by extracting transcript with Whisper and analyzing with EthicalEye.

**Request Body (multipart/form-data):**
```
video: [video file]
title: "Video title"
description: "Video description"
```

**Response (JSON):**
```json
{
    "status": "success",
    "result": "not safe",
    "confidence": 0.944,
    "text_length": 395,
    "language": "en"
}
```

**Example using curl:**
```bash
curl -X POST http://localhost:5000/api/analyze-video \
  -F "video=@your_video.mp4" \
  -F "title=My Video Title" \
  -F "description=This video explains programming concepts"
```

**Example using Python:**
```python
import requests

url = "http://localhost:5000/api/analyze-video"
files = {
    'video': open('your_video.mp4', 'rb')
}
data = {
    'title': 'My Video Title',
    'description': 'This video explains programming concepts'
}

response = requests.post(url, files=files, data=data)
result = response.json()
print(f"Result: {result['result']}")
print(f"Confidence: {result['confidence']}")
print(f"Text Length: {result['text_length']} characters")
print(f"Language: {result['language']}")
```

---

### 3. Health Check API
**Endpoint:** `GET /health`

**Description:** Check if the service is running and models are loaded.

**Response (JSON):**
```json
{
    "status": "running",
    "ethical_eye_loaded": true,
    "whisper_loaded": true,
    "whisper_available": true
}
```

---

## Response Format

### Success Response
```json
{
    "status": "success",
    "result": "safe" | "not safe",
    "confidence": 0.0-1.0
}
```

### Error Response
```json
{
    "status": "error",
    "error": "Error description"
}
```

---

## Result Values

- **`"safe"`**: Content is safe for publication
- **`"not safe"`**: Content may be harmful or inappropriate

---

## Supported Video Formats

- MP4, AVI, MOV, MKV, WMV, FLV, WebM, M4V
- Maximum file size: 500MB

---

## Rate Limits

- No specific rate limits implemented
- Processing time depends on video length and content
- Text analysis: ~1-2 seconds
- Video analysis: ~30-90 seconds (depending on video length)

---

## Error Codes

- **400**: Bad Request (missing parameters, invalid file type)
- **500**: Internal Server Error (model loading issues, processing errors)

---

## Usage Examples

### JavaScript/Fetch
```javascript
// Text analysis
const response = await fetch('http://localhost:5000/api/analyze', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        text: 'Your text content here'
    })
});

const result = await response.json();
console.log(`Content is: ${result.result}`);
```

### Node.js/Axios
```javascript
const axios = require('axios');

// Video analysis
const formData = new FormData();
formData.append('video', videoFile);
formData.append('title', 'Video Title');
formData.append('description', 'Video Description');

const response = await axios.post('http://localhost:5000/api/analyze-video', formData);
console.log(`Video content is: ${response.data.result}`);
```

### PHP
```php
// Text analysis
$data = array('text' => 'Your text content here');
$options = array(
    'http' => array(
        'header'  => "Content-type: application/json\r\n",
        'method'  => 'POST',
        'content' => json_encode($data)
    )
);

$context  = stream_context_create($options);
$result = file_get_contents('http://localhost:5000/api/analyze', false, $context);
$response = json_decode($result, true);

echo "Content is: " . $response['result'];
``` 