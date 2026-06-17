# app.py - Enhanced Arabic Text Correction Backend
from flask import Flask, render_template, request, jsonify
from llama_cpp import Llama
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from PIL import Image
import os
import time
import re
import torch
import uuid
from datetime import datetime
import traceback

# ==================== FLASK SETUP ====================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'creative-arabic-editor-2024'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Set cache directories
os.environ['GGML_CACHE_DIR'] = 'E:\\Models\\cache'
os.environ['TRANSFORMERS_CACHE'] = 'E:\\Models\\transformers_cache'

# Create directories
for dir_path in ['E:\\Models\\cache', 'E:\\Models\\transformers_cache', 'static/uploads']:
    os.makedirs(dir_path, exist_ok=True)

# ==================== MODEL CONFIGURATION ====================
MODEL_CONFIGS = {
    "allam_q6": {
        "path": "E:\\Models\\ALLaM-7B-Instruct-preview-Q6_K.gguf",
        "description": "ALLaM 7B Q6_K - الذكاء الاصطناعي للتصحيح اللغوي",
        "type": "gguf",
        "context_size": 4096,
        "estimated_vram": 5.8
    },
    "ocr_model": {
        "path": "E:\\Models\\Arabic-handwritten-OCR-4bit-Qwen2.5-VL-3B-v2",
        "description": "Qwen2.5 VL 3B - التعرف الضوئي على النصوص العربية",
        "type": "transformers",
        "estimated_vram": 3.5
    }
}

# ==================== GLOBAL MODEL STATE ====================
current_model = None
current_model_type = "allam"  # Start with ALLaM loaded
ocr_processor = None
ocr_model = None

# ==================== TEXT CORRECTION PROMPT ====================
TEXT_CORRECTION_PROMPT = """أنت مصحح لغوي خبير في اللغة العربية الفصحى. مهمتك تصحيح النص مع الالتزام بما يلي:

🔍 **التصحيح النحوي والإملائي:**
- صحح الأخطاء النحوية في الإعراب والبناء
- صحح الأخطاء الإملائية في الكتابة
- صحح استخدام الحروف (التاء المربوطة والمفتوحة، الهمزات، الألف المقصورة)
- صحح التراكيب النحوية غير السليمة

📝 **تحسين الترقيم والمسافات:**
- اضبط علامات الترقيم (النقاط، الفواصل، الفاصلة المنقوطة)
- صحح المسافات بين الكلمات والجمل
- تأكد من التناسق في استخدام علامات الاقتباس والأقواس

🎯 **الحفاظ على المعنى والسياق:**
- احتفظ بالمعنى الأصلي للنص تماماً
- لا تغير المفردات إلا لتصحيح الخطأ
- احترم سياق النص وأسلوب الكاتب
- لا تعيد صياغة الجمل إلا إذا كانت غير صحيحة نحويًا

⚡ **التحسينات المسموحة فقط:**
- تصحيح الأخطاء اللغوية فقط
- تحسين وضوح الجملة إذا كانت غامضة بسبب خطأ نحوي
- توحيد صيغ الأفعال والأزمنة إذا كان هناك تناقض
- تصحيح الترتيب المنطقي للكلمات في الجملة إذا كان هناك خطأ

🚫 **ما يجب تجنبه تماماً:**
- لا تعيد صياغة النص بشكل إبداعي
- لا تضيف كلمات أو عبارات جديدة
- لا تحذف أي جزء من النص الأصلي
- لا تغير الأسلوب الأدبي أو البلاغي
- لا تحسن المفردات باستخدام مرادفات

📋 **الخروج:**
أعد النص المصحح فقط دون أي شروحات أو تعليقات إضافية.
يجب أن يكون النص المصحح محافظاً على النص الأصلي قدر الإمكان مع تصحيح الأخطاء اللغوية فقط."""

# ==================== GPU MANAGEMENT ====================
def get_gpu_status():
    """Check GPU memory status"""
    if torch.cuda.is_available():
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        allocated_memory = torch.cuda.memory_allocated(0) / (1024**3)
        free_memory = total_memory - allocated_memory
        return {
            "available": True,
            "total_gb": round(total_memory, 2),
            "allocated_gb": round(allocated_memory, 2),
            "free_gb": round(free_memory, 2)
        }
    return {"available": False}

def calculate_available_vram():
    """Calculate available VRAM for model loading"""
    gpu_status = get_gpu_status()
    if not gpu_status["available"]:
        return 0
    
    # Reserve 1GB for system operations
    available_vram = gpu_status["free_gb"] - 1.0
    return max(0, available_vram)

def unload_current_model():
    """Unload current model from GPU memory"""
    global current_model, current_model_type, ocr_processor, ocr_model
    
    print("🔄 تفريغ النماذج من الذاكرة...")
    
    # Unload GGUF model
    if current_model is not None:
        try:
            del current_model
            current_model = None
        except Exception as e:
            print(f"❌ Error unloading GGUF model: {e}")
    
    # Unload transformers models
    if ocr_processor is not None:
        try:
            del ocr_processor
            ocr_processor = None
        except Exception as e:
            print(f"❌ Error unloading OCR processor: {e}")
    
    if ocr_model is not None:
        try:
            del ocr_model
            ocr_model = None
        except Exception as e:
            print(f"❌ Error unloading OCR model: {e}")
    
    # Force garbage collection and clear GPU cache
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print("✅ تم تفريغ النماذج من الذاكرة")

# ==================== MODEL LOADING FUNCTIONS ====================
def load_allam_model():
    """Load ALLaM model for text correction"""
    global current_model, current_model_type
    
    if current_model_type == "allam" and current_model is not None:
        print("✅ ALLaM model already loaded")
        return True, "ALLaM model ready"
    
    # Unload any existing model
    unload_current_model()
    
    try:
        print("🚀 جاري تحميل نموذج ALLaM للتصحيح...")
        
        model_path = MODEL_CONFIGS["allam_q6"]["path"]
        if not os.path.exists(model_path):
            return False, "ALLaM model file not found"
        
        # Calculate optimal GPU layers
        available_vram = calculate_available_vram()
        model_vram = MODEL_CONFIGS["allam_q6"]["estimated_vram"]
        
        if available_vram >= model_vram:
            gpu_layers = -1  # Use all layers
            print(f"🎯 تحميل كامل النموذج في GPU ({model_vram}GB)")
        else:
            gpu_layers = 0  # Use CPU only
            print(f"⚠️  ذاكرة GPU غير كافية، جاري استخدام CPU")
        
        # Load model with optimized settings
        model_params = {
            "model_path": model_path,
            "n_ctx": 4096,
            "n_gpu_layers": gpu_layers,
            "n_threads": 12,
            "verbose": False,
            "use_mlock": False,
            "use_mmap": True,
            "n_batch": 1024,
            "low_vram": False,
            "f16_kv": True,
            "flash_attn": True,
        }
        
        current_model = Llama(**model_params)
        current_model_type = "allam"
        
        print("✅ تم تحميل نموذج ALLaM بنجاح")
        return True, "ALLaM model loaded successfully"
        
    except Exception as e:
        print(f"❌ Error loading ALLaM model: {e}")
        traceback.print_exc()
        return False, f"Failed to load ALLaM: {str(e)}"

def load_ocr_model():
    """Load OCR model for text extraction"""
    global ocr_processor, ocr_model, current_model_type
    
    if current_model_type == "ocr" and ocr_model is not None:
        print("✅ OCR model already loaded")
        return True, "OCR model ready"
    
    # Unload any existing model
    unload_current_model()
    
    try:
        print("🔍 جاري تحميل نموذج التعرف الضوئي...")
        
        model_path = MODEL_CONFIGS["ocr_model"]["path"]
        
        # Load processor and model
        ocr_processor = AutoProcessor.from_pretrained(model_path)
        ocr_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True
        )
        
        current_model_type = "ocr"
        
        print("✅ تم تحميل نموذج OCR بنجاح")
        return True, "OCR model loaded successfully"
        
    except Exception as e:
        print(f"❌ Error loading OCR model: {e}")
        traceback.print_exc()
        return False, f"Failed to load OCR: {str(e)}"

# ==================== TEXT PROCESSING FUNCTIONS ====================
def create_correction_prompt(text: str):
    """Create correction prompt for ALLaM model"""
    return f"""<s>[INST] <<SYS>>
{TEXT_CORRECTION_PROMPT}
<</SYS>>

{text} [/INST]"""

def get_stop_tokens():
    """Get stop tokens for ALLaM model"""
    return ["</s>", "[INST]", "<<SYS>>", "Note:", "الشرح:", "النص المصحح:", "التصحيح:"]

def clean_model_response(generated_text, original_text):
    """Clean model response"""
    if not generated_text:
        return original_text
    
    # Extract response from ALLaM output
    inst_marker = "[/INST]"
    if inst_marker in generated_text:
        response_start = generated_text.find(inst_marker) + len(inst_marker)
        response_text = generated_text[response_start:].strip()
    else:
        response_text = generated_text.strip()
    
    # Remove common prefixes
    prefixes = ["النص المصحح:", "التصحيح:", "Corrected text:", "النص بعد التصحيح:"]
    for prefix in prefixes:
        if response_text.startswith(prefix):
            response_text = response_text[len(prefix):].strip()
    
    # Clean up text
    response_text = re.sub(r'\s+', ' ', response_text).strip()
    
    return response_text

def correct_text_with_allam(text):
    """Correct text using ALLaM model"""
    if current_model_type != "allam":
        success, message = load_allam_model()
        if not success:
            return text, message
    
    try:
        prompt = create_correction_prompt(text)
        stop_tokens = get_stop_tokens()
        
        print(f"🔧 Processing text correction for text: {text[:50]}...")
        
        # Generate correction
        response = current_model(
            prompt=prompt,
            max_tokens=min(len(text) + 150, 768),
            temperature=0.1,
            top_p=0.8,
            stop=stop_tokens,
            echo=False,
            stream=False
        )
        
        generated_text = response['choices'][0]['text'].strip()
        corrected_text = clean_model_response(generated_text, text)
        
        print(f"✅ Correction completed: {corrected_text[:50]}...")
        return corrected_text, "Success"
        
    except Exception as e:
        print(f"❌ Error in text correction: {e}")
        traceback.print_exc()
        return text, f"Error: {str(e)}"

def track_text_changes(original_text, corrected_text):
    """Track changes between original and corrected text"""
    import difflib
    
    original_words = original_text.split()
    corrected_words = corrected_text.split()
    
    matcher = difflib.SequenceMatcher(None, original_words, corrected_words)
    
    changes = {
        'added': 0,
        'changed': 0,
        'removed': 0
    }
    
    highlighted_text = corrected_text
    
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'replace':
            # Words changed
            changes['changed'] += (j2 - j1)
            # Highlight changed words in the text
            changed_words = ' '.join(corrected_words[j1:j2])
            highlighted_text = highlighted_text.replace(
                changed_words, 
                f'<span class="text-changed">{changed_words}</span>', 
                1
            )
        elif tag == 'delete':
            # Words removed
            changes['removed'] += (i2 - i1)
        elif tag == 'insert':
            # Words added
            changes['added'] += (j2 - j1)
            # Highlight added words in the text
            added_words = ' '.join(corrected_words[j1:j2])
            highlighted_text = highlighted_text.replace(
                added_words, 
                f'<span class="text-added">{added_words}</span>', 
                1
            )
    
    return changes, highlighted_text

# ==================== OCR PROCESSING FUNCTIONS ====================
def process_vision_info(messages):
    """Process vision information for OCR model"""
    image_inputs = []
    for message in messages:
        if isinstance(message["content"], list):
            for item in message["content"]:
                if item["type"] == "image":
                    image = item["image"]
                    if isinstance(image, str):
                        image = Image.open(image).convert("RGB")
                    elif isinstance(image, Image.Image):
                        pass
                    else:
                        raise ValueError(f"Unsupported image type: {type(image)}")
                    image_inputs.append(image)
    return image_inputs if image_inputs else None

def extract_text_with_ocr(image_path):
    """Extract text from image using OCR model"""
    if current_model_type != "ocr":
        success, message = load_ocr_model()
        if not success:
            return "", message
    
    try:
        print(f"🖼️ Processing image: {image_path}")
        
        # Prepare messages for OCR
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": "Read the Arabic handwritten text in this image carefully. Understand the context and correct miswritten or unclear letters. Return a clean readable Arabic text with corrected spelling. If a word is unclear, infer the most logical word based on context. Output only the final corrected Arabic text."},
                ],
            }
        ]

        # Apply chat template
        text = ocr_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Process vision info
        image_inputs = process_vision_info(messages)

        # Prepare inputs
        inputs = ocr_processor(
            text=[text],
            images=image_inputs,
            padding=True,
            return_tensors="pt"
        ).to(ocr_model.device)

        # Generate OCR text
        generated = ocr_model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=ocr_processor.tokenizer.pad_token_id
        )

        input_len = inputs.input_ids.shape[1]
        
        # Decode output
        ocr_text = ocr_processor.batch_decode(
            generated[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]

        # Clean output
        clean_text = re.sub(r"<[^>]+>", "", ocr_text).strip()
        
        print(f"✅ OCR extracted: {clean_text[:100]}...")
        return clean_text, "Success"
        
    except Exception as e:
        print(f"❌ Error in OCR processing: {e}")
        traceback.print_exc()
        return "", f"Error: {str(e)}"

# ==================== FLASK ROUTES ====================
@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/api/health')
def api_health():
    """Health check with GPU status"""
    gpu_status = get_gpu_status()
    return jsonify({
        "status": "healthy",
        "current_model": current_model_type,
        "gpu_status": gpu_status,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/correct-text', methods=['POST'])
def api_correct_text():
    """Correct text with change tracking"""
    try:
        data = request.get_json()
        text = data.get('text', '').strip()
        track_changes = data.get('track_changes', False)
        
        if not text:
            return jsonify({'success': False, 'error': 'الرجاء إدخال نص'})
        
        if len(text) > 5000:
            return jsonify({'success': False, 'error': 'النص طويل جداً. الحد الأقصى 5000 حرف'})
        
        print(f"📝 Processing text correction for text length: {len(text)}")
        
        # Ensure ALLaM is loaded
        if current_model_type != "allam":
            load_allam_model()
        
        start_time = time.time()
        corrected_text, status = correct_text_with_allam(text)
        processing_time = time.time() - start_time
        
        if status != "Success":
            return jsonify({'success': False, 'error': status})
        
        # Track changes if requested
        changes = None
        highlighted_text = None
        if track_changes:
            changes, highlighted_text = track_text_changes(text, corrected_text)
        
        # Calculate statistics
        original_words = len(text.split())
        corrected_words = len(corrected_text.split())
        
        # Count changes more accurately
        changes_count = sum(1 for a, b in zip(text.split(), corrected_text.split() + [''] * max(0, len(text.split()) - len(corrected_text.split()))) if a != b)
        
        change_percentage = (changes_count / max(original_words, 1)) * 100
        
        if change_percentage > 20:
            improvement = "عالية"
        elif change_percentage > 10:
            improvement = "متوسطة" 
        elif change_percentage > 0:
            improvement = "طفيفة"
        else:
            improvement = "لا توجد"
        
        response_data = {
            'success': True,
            'original_text': text,
            'processed_text': corrected_text,
            'mode': 'correction',
            'processing_time': f"{processing_time:.2f} seconds",
            'stats': {
                'original_words': original_words,
                'processed_words': corrected_words,
                'changes_made': changes_count,
                'change_percentage': round(change_percentage, 1),
                'improvement_level': improvement
            }
        }
        
        # Add change tracking data if available
        if changes and highlighted_text:
            response_data['changes'] = changes
            response_data['processed_text_highlighted'] = highlighted_text
        
        return jsonify(response_data)
        
    except Exception as e:
        print(f"❌ Error in text correction API: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/ocr-extract', methods=['POST'])
def api_ocr_extract():
    """Extract text from image"""
    try:
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'لم يتم تقديم صورة'})
        
        image_file = request.files['image']
        if image_file.filename == '':
            return jsonify({'success': False, 'error': 'لم يتم اختيار صورة'})
        
        # Save uploaded image temporarily
        filename = f"ocr_{uuid.uuid4().hex}.png"
        filepath = os.path.join('static', 'uploads', filename)
        image_file.save(filepath)
        
        print(f"🔍 Processing OCR for image: {filename}")
        
        # Extract text (this will load OCR model and unload ALLaM)
        extracted_text, status = extract_text_with_ocr(filepath)
        
        # Clean up temporary file
        try:
            os.remove(filepath)
        except:
            pass
        
        if status != "Success":
            return jsonify({'success': False, 'error': status})
        
        return jsonify({
            'success': True,
            'extracted_text': extracted_text,
            'filename': filename
        })
        
    except Exception as e:
        print(f"❌ Error in OCR API: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/switch-to-allam', methods=['POST'])
def api_switch_to_allam():
    """Switch back to ALLaM model"""
    try:
        success, message = load_allam_model()
        return jsonify({
            'success': success,
            'message': message,
            'gpu_status': get_gpu_status()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/gpu-status', methods=['GET'])
def api_gpu_status():
    """Get GPU status"""
    return jsonify(get_gpu_status())

# ==================== APPLICATION STARTUP ====================
print("🚀 Starting Enhanced Creative Arabic Text Editor...")
load_allam_model()

if __name__ == '__main__':
    print("🌐 Server running on http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)