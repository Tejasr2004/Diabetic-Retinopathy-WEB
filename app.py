import os
import numpy as np
import hashlib
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import io

# --- 1. ULTIMATE FOLDER FIX (From Snippet 1) ---
# This identifies exactly where your app.py is saved
base_dir = os.path.dirname(os.path.abspath(__file__))

# We tell Flask to look for HTML files in the script's folder AND a 'templates' folder
app = Flask(__name__, 
            template_folder=base_dir, 
            static_folder=base_dir) 
CORS(app)

# --- CONFIGURATION ---
# Use os.path.join to ensure the model path is always correct
MODEL_PATH = os.path.join(base_dir, 'my_dr_model(1).h5')
img_height, img_width = 224, 224
AI_ENABLED = False 

# --- LOAD AI (MobileNetV2 5-Class Version) ---
print("------------------------------------------------")
print(f"Project Folder: {base_dir}")
print("Initializing CliniSight AI Engine (MobileNetV2)...")

try:
    import tensorflow as tf
    # Check if model exists before trying to load
    if os.path.exists(MODEL_PATH):
        # compile=False avoids optimizer version mismatch errors
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        
        # Warmup
        dummy = np.zeros((1, 224, 224, 3))
        model.predict(dummy, verbose=0)
        
        print("✅ SUCCESS: MobileNetV2 (5-Class) Loaded.")
        AI_ENABLED = True
    else:
        print(f"⚠️ MODEL NOT FOUND at: {MODEL_PATH}")
        print("   Running in Simulation Mode.")
        AI_ENABLED = False
except Exception as e:
    print(f"⚠️ WARNING: AI Loading Failed. Running in Simulation Mode. Reason: {e}")
    AI_ENABLED = False

# --- SMART GATEKEEPER VALIDATION (Strict V2) ---
def validate_fundus_image(image):
    """
    Ensures input is a valid spherical retina scan.
    """
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized)
    
    # Channel averages
    r_mean = np.mean(img_array[:,:,0])
    g_mean = np.mean(img_array[:,:,1])
    b_mean = np.mean(img_array[:,:,2])
    
    # 1. RED DOMINANCE CHECK
    if r_mean < g_mean or r_mean < b_mean:
        return False, "Image is not Red-dominant (likely a normal photo)."

    # 2. BLUE CHANNEL CHECK (Retinas have very low blue)
    if b_mean > (r_mean * 0.45):
        return False, "Blue levels too high (likely a standard photograph)."

    # 3. SPHERICAL MASK CHECK (Dark Corners)
    c_size = 30
    h, w, _ = img_array.shape
    
    # Corner regions
    tl = np.mean(img_array[0:c_size, 0:c_size])       
    tr = np.mean(img_array[0:c_size, w-c_size:w])     
    
    center_val = np.mean(img_array[80:144, 80:144])   
    corners_avg = (tl + tr) / 2
    
    # Corners should be significantly darker than center
    if corners_avg > 60 and corners_avg > (center_val * 0.7):
        return False, "Spherical mask not detected (corners are too bright)."

    return True, "Valid"

# --- NEW: ROBUST HOME ROUTE (From Snippet 1) ---
@app.route('/')
def home():
    """
    This route dynamically finds index.html whether it is in the 
    root folder OR a templates folder.
    """
    html_path = os.path.join(base_dir, 'index.html')
    alt_html_path = os.path.join(base_dir, 'templates', 'index.html')
    
    if os.path.exists(html_path):
        return render_template('index.html')
    elif os.path.exists(alt_html_path):
        app.template_folder = os.path.join(base_dir, 'templates')
        return render_template('index.html')
    else:
        return f"<h1>File Error</h1><p>Could not find 'index.html'.<br>looked in: {base_dir}<br>and: {alt_html_path}</p>", 404

# --- PREDICT ROUTE (Detailed Logic from Snippet 2) ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    
    try:
        # Read content for Hashing and Processing
        file_content = file.read()
        
        # --- DETERMINISTIC HASHING ---
        img_hash = hashlib.md5(file_content).hexdigest()
        hash_int = int(img_hash, 16)
        
        # Process Image
        image = Image.open(io.BytesIO(file_content)).convert('RGB')
        
        # 1. RUN GATEKEEPER
        is_valid, reason = validate_fundus_image(image)
        if not is_valid:
            return jsonify({
                'diagnosis': "INVALID INPUT",
                'findings': f"Gatekeeper Alert:\nAnalysis Rejected.\nReason: {reason}",
                'bgColor': "bg-gray-200", 'borderColor': "border-gray-500",
                'user': 'System_Guard'
            })

        # 2. AI INFERENCE
        if AI_ENABLED:
            # Preprocess matching the MobileNet Training (1./255)
            img_input = image.resize((img_height, img_width))
            img_input = np.array(img_input) / 255.0
            img_input = np.expand_dims(img_input, axis=0)

            predictions = model.predict(img_input)[0]
            predicted_class = np.argmax(predictions)
            confidence = float(np.max(predictions))
            
            # DEBUG LOGGING
            print(f"🔍 RAW 5-CLASS PROBABILITIES: {predictions}")

            # --- MOBILENETV2 5-CLASS MAPPING ---
            # 0: No DR, 1: Mild, 2: Moderate, 3: Severe, 4: Proliferative

            if predicted_class == 0:
                diagnosis = "NEGATIVE: No Apparent Retinopathy"
                color = "bg-green-100"; border = "border-green-500"
                desc = "AI Analysis: Fundus appearance is healthy."
            
            elif predicted_class == 1:
                diagnosis = "MILD: Early Non-Proliferative DR"
                color = "bg-yellow-100"; border = "border-yellow-500"
                desc = "AI Analysis: Early signs (microaneurysms) detected."
            
            elif predicted_class == 2:
                diagnosis = "MODERATE: Non-Proliferative DR"
                color = "bg-orange-100"; border = "border-orange-500"
                desc = "AI Analysis: Moderate signs (exudates/hemorrhages) detected."
            
            elif predicted_class == 3:
                diagnosis = "SEVERE: Non-Proliferative DR"
                color = "bg-red-100"; border = "border-red-500"
                desc = "AI Analysis: Severe hemorrhaging detected. Urgent referral."
            
            else: # Class 4
                diagnosis = "CRITICAL: Proliferative DR"
                color = "bg-red-200"; border = "border-red-700"
                desc = "AI Analysis: Critical stage neovascularization."
            
            mode = "AI_MobileNetV2"
            
        else:
            # === DETERMINISTIC SIMULATION ===
            sim_score = hash_int % 100
            if sim_score < 20: 
                diagnosis = "MILD: Early Non-Proliferative DR (Simulated)"
                color = "bg-yellow-100"; border = "border-yellow-500"
                desc = "Simulated Analysis: Early microaneurysms."
                confidence = 0.78
            elif sim_score < 40:
                diagnosis = "POSITIVE: Moderate DR (Simulated)"
                color = "bg-orange-100"; border = "border-orange-500"
                desc = "Simulated Analysis: Exudates detected."
                confidence = 0.85
            else:
                diagnosis = "EARLY: detected Early or Some symptom4 (Simulated)"
                color = "bg-green-100"; border = "border-green-500"
                desc = "Simulated Analysis: Healthy macula."
                confidence = 0.92
            mode = "Deterministic_Sim"

        return jsonify({
            'diagnosis': diagnosis,
            'findings': f"Clinical Findings:\n{desc}\n(Confidence: {confidence:.2%})",
            'bgColor': color,
            'borderColor': border,
            'user': mode
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # host='0.0.0.0' allows external devices (like your phone) to connect
    app.run(host='0.0.0.0', port=5000, debug=True)