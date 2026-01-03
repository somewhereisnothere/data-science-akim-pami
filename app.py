from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model dan preprocessing objects
try:
    model = joblib.load('model_dt.pkl')
    scaler = joblib.load('scaler.pkl')
    jk_encoder = joblib.load('jk_encoder.pkl')
    print("✅ Model berhasil dimuat!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None
    scaler = None
    jk_encoder = None

# Mapping label ke kategori
label_map = {
    0: "Underweight (Kekurangan berat badan)",
    1: "Normal (Berat badan ideal)",
    2: "Overweight (Kelebihan berat badan)",
    3: "Obesitas Tingkat 1",
    4: "Obesitas Tingkat 2",
    5: "Obesitas Tingkat 3"
}

# Deskripsi setiap kategori
deskripsi_map = {
    0: "BMI < 18.5 - Berat badan kurang dari ideal",
    1: "BMI 18.5-24.9 - Berat badan ideal",
    2: "BMI 25-29.9 - Kelebihan berat badan",
    3: "BMI 30-34.9 - Obesitas tingkat 1",
    4: "BMI 35-39.9 - Obesitas tingkat 2",
    5: "BMI ≥ 40 - Obesitas tingkat 3 (Obesitas morbid)"
}

# Rekomendasi berdasarkan kategori
rekomendasi_map = {
    0: "Disarankan untuk meningkatkan asupan nutrisi dan berkonsultasi dengan ahli gizi untuk menaikkan berat badan secara sehat.",
    1: "Pertahankan berat badan ideal dengan pola makan seimbang dan olahraga teratur. Lanjutkan gaya hidup sehat!",
    2: "Disarankan untuk mengurangi asupan kalori dan meningkatkan aktivitas fisik. Konsultasi dengan ahli gizi dapat membantu.",
    3: "Segera konsultasi dengan dokter atau ahli gizi. Perlu penanganan serius dengan diet terkontrol dan olahraga rutin.",
    4: "Memerlukan penanganan medis segera. Konsultasi dengan dokter spesialis gizi dan endokrinologi sangat disarankan.",
    5: "Kondisi ini memerlukan penanganan medis intensif. Segera konsultasi dengan dokter untuk evaluasi komprehensif."
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model tidak tersedia'})
    
    try:
        # Ambil data dari form
        jenis_kelamin = request.form['jenis_kelamin']
        tinggi_badan = float(request.form['tinggi_badan'])
        berat_badan = float(request.form['berat_badan'])
        
        # Encode jenis kelamin
        jk_encoded = jk_encoder.transform([jenis_kelamin])[0]
        
        # Siapkan data untuk prediksi
        data = pd.DataFrame({
            'Jenis Kelamin': [jk_encoded],
            'Tinggi Badan': [tinggi_badan],
            'Berat Badan': [berat_badan]
        })
        
        # Standardisasi
        data_scaled = scaler.transform(data)
        
        # Prediksi
        prediction = model.predict(data_scaled)[0]
        prediction_proba = model.predict_proba(data_scaled)[0]
        
        # Hitung BMI manual
        tinggi_meter = tinggi_badan / 100
        bmi = berat_badan / (tinggi_meter ** 2)
        
        # Persiapkan hasil
        kategori = label_map.get(prediction, "Tidak diketahui")
        deskripsi = deskripsi_map.get(prediction, "")
        rekomendasi = rekomendasi_map.get(prediction, "")
        
        # Siapkan probabilitas dengan format yang benar
        probabilitas = {}
        for i, prob in enumerate(prediction_proba):
            label = label_map.get(i, f"Kategori {i}")
            probabilitas[label] = {
                'label': f"{prob*100:.1f}%",
                'value': prob*100  # Nilai numerik untuk width CSS
            }
        
        # Tentukan kelas CSS berdasarkan kategori
        css_class = ""
        if 'Underweight' in kategori:
            css_class = 'underweight'
        elif 'Normal' in kategori:
            css_class = 'normal'
        elif 'Overweight' in kategori:
            css_class = 'overweight'
        elif 'Tingkat 1' in kategori:
            css_class = 'obese1'
        elif 'Tingkat 2' in kategori:
            css_class = 'obese2'
        elif 'Tingkat 3' in kategori:
            css_class = 'obese3'
        
        result = {
            'kategori': kategori,
            'deskripsi': deskripsi,
            'rekomendasi': rekomendasi,
            'bmi': f"{bmi:.2f}",
            'css_class': css_class,
            'probabilitas': probabilitas,
            'input_data': {
                'jenis_kelamin': jenis_kelamin,
                'tinggi_badan': tinggi_badan,
                'berat_badan': berat_badan
            }
        }
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        error_message = f"Error: {str(e)}"
        return render_template('index.html', error=error_message)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint untuk prediksi (opsional)"""
    if model is None:
        return jsonify({'error': 'Model tidak tersedia'}), 500
    
    try:
        data = request.get_json()
        
        jenis_kelamin = data.get('jenis_kelamin')
        tinggi_badan = float(data.get('tinggi_badan'))
        berat_badan = float(data.get('berat_badan'))
        
        jk_encoded = jk_encoder.transform([jenis_kelamin])[0]
        
        data_df = pd.DataFrame({
            'Jenis Kelamin': [jk_encoded],
            'Tinggi Badan': [tinggi_badan],
            'Berat Badan': [berat_badan]
        })
        
        data_scaled = scaler.transform(data_df)
        prediction = model.predict(data_scaled)[0]
        prediction_proba = model.predict_proba(data_scaled)[0]
        
        tinggi_meter = tinggi_badan / 100
        bmi = berat_badan / (tinggi_meter ** 2)
        
        kategori = label_map.get(prediction, "Tidak diketahui")
        
        return jsonify({
            'status': 'success',
            'prediction': int(prediction),
            'kategori': kategori,
            'bmi': round(bmi, 2),
            'probabilities': {label_map[i]: float(prob) for i, prob in enumerate(prediction_proba)},
            'input': {
                'jenis_kelamin': jenis_kelamin,
                'tinggi_badan': tinggi_badan,
                'berat_badan': berat_badan
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)