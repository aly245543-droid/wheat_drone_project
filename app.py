from flask import Flask, render_template, request, jsonify
from PIL import Image
import numpy as np
import tensorflow as tf # استدعاء المكتبة لتشغيل التدريب الحقيقي
import os

app = Flask(__name__)

# 📝 ضعي الاسم الدقيق للملف الذي قمتِ بتنزيله من كاكل هنا:
MODEL_NAME = 'wheat_model.h5' 

# التحقق من وجود الملف في مجلد المشروع
if os.path.exists(MODEL_NAME):
    model = tf.keras.models.load_model(MODEL_NAME)
    print(f"✅ تم بنجاح ربط وتحميل نموذج كاكل الحقيقي: {MODEL_NAME}")
else:
    model = None
    print(f"⚠️ تنبيه: لم يتم العثور على الملف '{MODEL_NAME}' في مجلد المشروع! يرجى نقله للمجلد أولاً.")

# الأصناف الثلاثة المعتمدة لفريق Intelligent Aerial Vision Team
CLASS_NAMES = ['Healthy (سليم)', 'Powdery Mildew (البياض الدقيقي)', 'Wheat Rust (صدأ القمح)']

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        if model is null or model is None:
            return jsonify({'error': 'ملف النموذج المدرب غير متصل بالسيرفر حالياً.'}), 500

        # 1. قراءة الصورة الحقيقية التي رفعها المستخدم
        img = Image.open(file.stream).convert('RGB')
        
        # 2. تحجيم الصورة وتجهيز مصفوفاتها العصبية (동일한入力サイズ)
        img_resized = img.resize((224, 224)) # تأكدي إن كان تدريبكِ على أبعاد 224 أو 150
        img_np = np.array(img_resized) / 255.0  # تمليس قيم البكسلات (Normalization)
        img_input = np.expand_dims(img_np, axis=0) # تهيئة الأبعاد كـ Batch

        # 3. التنبؤ الحقيقي الصارم عبر شبكة الذكاء الاصطناعي المدربة
        predictions = model.predict(img_input)
        predicted_index = np.argmax(predictions[0]) # جلب الصنف صاحب أعلى احتمالية حقيقية
        
        predicted_class = CLASS_NAMES[predicted_index]
        confidence = float(predictions[0][predicted_index]) * 100
        confidence_str = f"{round(confidence, 2)}%"

        # 4. إرسال النتائج الحقيقية والثابتة للمتصفح دون أي عشوائية
        return jsonify({
            'prediction': predicted_class,
            'confidence': confidence_str
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)