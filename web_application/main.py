import os
import cv2
import json
import numpy as np
import tensorflow as tf
from flask import Blueprint, render_template, request, flash, current_app, redirect, url_for, jsonify
from flask_login import login_required, current_user
from werkzeug.utils import secure_filename
from datetime import datetime
from ultralytics import YOLO
from groq import Groq
from dotenv import load_dotenv
from .app import db
from .models import Analysis, Conversation, ChatMessage

dotenv_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env')
load_dotenv(dotenv_path=dotenv_path)
try:
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    print("✅ Groq client initialized successfully!")
except Exception as e:
    print(f"❌ Error initializing Groq client: {e}")
    groq_client = None

models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

try:
    plant_identifier_model = YOLO(os.path.join(models_dir, 'plant_identifier.pt'))
    print("✅ Plant Identifier YOLO model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading Plant Identifier model: {e}")
    plant_identifier_model = None

try:
    yolo_plant_detector = YOLO(os.path.join(models_dir, 'yolo_plant_detector.pt'))
    
    SPECIALIST_CNN_MODELS = {
        'apple': tf.keras.models.load_model(os.path.join(models_dir, 'apple_disease_classifier.keras')),
        'capsicum': tf.keras.models.load_model(os.path.join(models_dir, 'capsicum_disease_classifier.keras')),
        'cherry': tf.keras.models.load_model(os.path.join(models_dir, 'cherry_disease_classifier.keras')),
        'corn': tf.keras.models.load_model(os.path.join(models_dir, 'corn_disease_classifier.keras')),
        'potato': tf.keras.models.load_model(os.path.join(models_dir, 'potato_disease_classifier.keras')),
        'rice': tf.keras.models.load_model(os.path.join(models_dir, 'rice_disease_classifier.keras')),
        'tomato': tf.keras.models.load_model(os.path.join(models_dir, 'tomato_disease_classifier.keras')),
        'grape': tf.keras.models.load_model(os.path.join(models_dir, 'grape_disease_classifier.keras')),
        'peach': tf.keras.models.load_model(os.path.join(models_dir, 'peach_disease_classifier.keras')),
        'strawberry': tf.keras.models.load_model(os.path.join(models_dir, 'strawberry_disease_classifier.keras'))
    }
    SPECIALIST_CNN_LABELS = {
        'apple': {v: k for k, v in json.load(open(os.path.join(models_dir, 'apple_class_indices.json'))).items()},
        'capsicum': {v: k for k, v in json.load(open(os.path.join(models_dir, 'capsicum_class_indices.json'))).items()},
        'cherry': {v: k for k, v in json.load(open(os.path.join(models_dir, 'cherry_class_indices.json'))).items()},
        'corn': {v: k for k, v in json.load(open(os.path.join(models_dir, 'corn_class_indices.json'))).items()},
        'potato': {v: k for k, v in json.load(open(os.path.join(models_dir, 'potato_class_indices.json'))).items()},
        'rice': {v: k for k, v in json.load(open(os.path.join(models_dir, 'rice_class_indices.json'))).items()},
        'tomato': {v: k for k, v in json.load(open(os.path.join(models_dir, 'tomato_class_indices.json'))).items()},
        'grape': {v: k for k, v in json.load(open(os.path.join(models_dir, 'grape_class_indices.json'))).items()},
        'peach': {v: k for k, v in json.load(open(os.path.join(models_dir, 'peach_class_indices.json'))).items()},
        'strawberry': {v: k for k, v in json.load(open(os.path.join(models_dir, 'strawberry_class_indices.json'))).items()}
    }
    print("✅ All specialist models loaded successfully!")
except Exception as e:
    print(f"❌ Error loading specialist models: {e}")
    yolo_plant_detector = None
    SPECIALIST_CNN_MODELS = {}

PLANT_GROWTH_STAGES = {
    'tomato': {"Germination": 15, "Vegetative": 45, "Flowering": 70, "Fruiting": 100},
    'rice': {"Germination": 10, "Tillering": 40, "Panicle Initiation": 65, "Flowering": 90, "Ripening": 120},
    'corn': {"Germination": 7, "Vegetative (V1-Vn)": 40, "Tasseling (VT)": 60, "Silking (R1)": 70, "Maturity": 110},
    'potato': {"Sprouting": 20, "Vegetative": 40, "Tuber Formation": 70, "Maturation": 100},
    'apple': {"Dormancy": 90, "Bud Break": 100, "Flowering": 120, "Fruit Set": 140, "Harvest": 200},
    'capsicum': {"Germination": 10, "Seedling": 30, "Vegetative": 60, "Flowering": 80, "Fruiting": 120},
    'cherry': {"Dormancy": 90, "Bud Break": 100, "Flowering": 115, "Fruit Set": 130, "Harvest": 180},
    'grape': {"Bud Break": 20, "Flowering": 60, "Fruit Set": 75, "Veraison": 110, "Harvest": 160},
    'peach': {"Flowering": 15, "Fruit Set": 45, "Ripening": 120, "Harvest": 150},
    'strawberry': {"Establishment": 20, "Flowering": 55, "Fruiting": 85, "Runnering": 110}
}

def get_recommendation_for_plant(plant_type, disease_key):
    """
    Dynamically loads recommendations from a JSON file,
    checking for multiple naming conventions.
    """
    recommendations_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'recommendations')
    
    # --- THIS IS THE FIX: Clean the plant_type and check for both naming conventions ---
    clean_plant_type = plant_type.replace('_leaf', '') # Ensures 'tomato_leaf' becomes 'tomato'
    
    # It will first look for 'tomato.json', and if not found, it will look for 'tomato_leaf.json'
    json_path_simple = os.path.join(recommendations_dir, f"{clean_plant_type}.json")
    json_path_with_leaf = os.path.join(recommendations_dir, f"{clean_plant_type}_leaf.json")

    json_path = None
    if os.path.exists(json_path_simple):
        json_path = json_path_simple
    elif os.path.exists(json_path_with_leaf):
        json_path = json_path_with_leaf
    else:
        # Add a print statement for easy debugging
        print(f"DEBUG: Recommendation file not found for plant: {clean_plant_type}")
        return None # No recommendation file found
    # ----------------------------------------------------

    with open(json_path, 'r') as f:
        recommendations_data = json.load(f)
        
    # Ensure disease_key is also clean (e.g., "Early Blight" -> "early_blight")
    clean_disease_key = disease_key.replace(' ', '_').lower()
    
    recommendation = recommendations_data.get(clean_disease_key)
    if not recommendation:
        print(f"DEBUG: Recommendation key '{clean_disease_key}' not found in {json_path}")

    return recommendation

def run_single_leaf_pipeline(image_path):
    if not plant_identifier_model or not SPECIALIST_CNN_MODELS:
        return {"error": "A required AI model is not available."}
    
    try:
        identifier_results = plant_identifier_model.predict(image_path, verbose=False)[0]
        if len(identifier_results.boxes) == 0:
            return {"error": "Could not identify the plant type from the image."}
        
        identifier_prediction_str = identifier_results.names[int(identifier_results.boxes[0].cls)]
        plant_type = identifier_prediction_str.split('___')[0].lower()

        if plant_type not in SPECIALIST_CNN_MODELS:
            return {"error": f"No specialist disease classifier is available for '{plant_type.title()}' yet."}
        
        specialist_cnn = SPECIALIST_CNN_MODELS[plant_type]
        specialist_labels = SPECIALIST_CNN_LABELS[plant_type]

        img = cv2.imread(image_path)
        target_size = specialist_cnn.input_shape[1:3]
        resized_img = cv2.resize(img, target_size)
        img_array = np.expand_dims(resized_img, axis=0) / 255.0
        
        cnn_prediction = specialist_cnn.predict(img_array, verbose=False)
        class_idx = np.argmax(cnn_prediction[0])
        confidence = cnn_prediction[0][class_idx] * 100
        disease_key = specialist_labels.get(class_idx, "Unknown")
        
        final_condition = f"{plant_type.title()} - {disease_key.replace('_', ' ').title()}"
        recommendation = get_recommendation_for_plant(plant_type, disease_key)

        return {"condition": final_condition, "confidence": confidence, "recommendation": recommendation}

    except Exception as e:
        print(f"SINGLE LEAF ERROR: {e}")
        return {"error": "An error occurred during analysis."}


def run_full_plant_pipeline(image_path, original_filename):
    """Analyzes a full plant image using the YOLO -> Specialist CNN pipeline."""
    if not yolo_plant_detector or not SPECIALIST_CNN_MODELS:
        return {"error": "Full plant analysis models are not available."}
    
    img = cv2.imread(image_path)
    if img is None: return {"error": "Could not read the uploaded image."}
    yolo_results = yolo_plant_detector(img, verbose=False)[0]

    if len(yolo_results.boxes) == 0:
        return {"summary": {"condition": "No plant leaves detected"}}
    
    plant_type = yolo_results.names[int(yolo_results.boxes[0].cls)].replace('_leaf', '')

    if plant_type not in SPECIALIST_CNN_MODELS:
        return {"error": f"No specialist disease classifier is available for '{plant_type.title()}'."}
    
    specialist_cnn = SPECIALIST_CNN_MODELS[plant_type]
    specialist_labels = SPECIALIST_CNN_LABELS[plant_type]
    target_size = specialist_cnn.input_shape[1:3]

    annotated_image_array = yolo_results.plot()
    annotated_filename = "annotated_" + original_filename
    cv2.imwrite(os.path.join(current_app.root_path, 'static/uploads', annotated_filename), annotated_image_array)

    leaf_details, all_predictions = [], []
    for i, box in enumerate(yolo_results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cropped_leaf = img[y1:y2, x1:x2]
        if cropped_leaf.size == 0: continue
        resized_leaf = cv2.resize(cropped_leaf, target_size)
        img_array = np.expand_dims(resized_leaf, axis=0) / 255.0
        cnn_prediction = specialist_cnn.predict(img_array, verbose=False)
        class_idx = np.argmax(cnn_prediction[0])
        confidence = cnn_prediction[0][class_idx] * 100
        label = specialist_labels.get(class_idx, "Unknown")
        leaf_details.append({"id": i + 1, "prediction": label.replace('_', ' ').title(), "confidence": confidence})
        all_predictions.append(label)

    healthy_count = len([p for p in all_predictions if 'healthy' in p.lower()])
    diseased_count = len(all_predictions) - healthy_count
    
    if diseased_count > 0:
        diseases_only = [p for p in all_predictions if 'healthy' not in p.lower()]
        primary_disease_key = max(set(diseases_only), key=diseases_only.count) if diseases_only else None
        condition = primary_disease_key.replace('_', ' ').title() if primary_disease_key else "Unknown Disease"
    else:
        primary_disease_key = "healthy"
        condition = "Healthy"

    recommendation = get_recommendation_for_plant(plant_type, primary_disease_key)
    summary = {"condition": condition, "total_leaves": len(all_predictions), "healthy_count": healthy_count, "diseased_count": diseased_count, "recommendation": recommendation}
    return {"annotated_filename": annotated_filename, "leaf_details": leaf_details, "summary": summary}

def get_growth_stage(plant_type, sowing_date_str):
    """Calculates the growth stage for a given plant type and sowing date."""
    if not sowing_date_str: 
        return "Not Provided", None
    
    # Clean the plant_type key (e.g., 'tomato_leaf' -> 'tomato')
    clean_plant_type = plant_type.replace('_leaf', '').lower()
    
    if clean_plant_type not in PLANT_GROWTH_STAGES:
        return "Guide not available", None
    try:
        sowing_date = datetime.strptime(sowing_date_str, '%Y-%m-%d')
        days = (datetime.now() - sowing_date).days
        
        stages = PLANT_GROWTH_STAGES[clean_plant_type]
        for stage, end_day in stages.items():
            if days <= end_day:
                return stage, days
        return "Mature / Post-Harvest", days
    except ValueError: 
        return "Invalid Date", None

# --- 3. MAIN BLUEPRINT & ROUTES ---
main = Blueprint('main', __name__)

@main.route('/')
def index(): return render_template('index.html')



@main.route('/predict-full-plant', methods=['GET', 'POST'])
@login_required
def predict_full_plant():
    if request.method == 'POST':
        if 'file' not in request.files or request.files['file'].filename == '':
            flash('No image selected', 'error'); return redirect(request.url)
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            upload_path = os.path.join(current_app.root_path, 'static/uploads', filename)
            file.save(upload_path)
            ai_results = run_full_plant_pipeline(upload_path, filename)
            if "error" in ai_results:
                flash(ai_results["error"], "error"); return render_template('predict_full_plant.html')
            
            if "summary" in ai_results:
                summary = ai_results['summary']
                new_analysis = Analysis(image_filename=filename, condition=summary.get('condition'), confidence=0, user_id=current_user.id)
                db.session.add(new_analysis); db.session.commit()

            prediction_data = ai_results
            return render_template('predict_full_plant.html', prediction_data=prediction_data)
    return render_template('predict_full_plant.html')

@main.route('/predict-leaf', methods=['GET', 'POST'])
@login_required
def predict_leaf():
    if request.method == 'POST':
        if 'file' not in request.files or request.files['file'].filename == '':
            flash('No image selected', 'error'); return redirect(request.url)
        file = request.files['file']
        if file:
            filename = secure_filename(file.filename)
            upload_path = os.path.join(current_app.root_path, 'static/uploads', filename)
            file.save(upload_path)
            ai_results = run_single_leaf_pipeline(upload_path)
            if "error" in ai_results:
                flash(ai_results["error"], "error"); return redirect(request.url)

            new_analysis = Analysis(image_filename=filename, condition=ai_results['condition'], confidence=ai_results['confidence'], user_id=current_user.id)
            db.session.add(new_analysis); db.session.commit()
            
            prediction_data = {"filename": filename, **ai_results}
            return render_template('predict_leaf.html', prediction_data=prediction_data)
    return render_template('predict_leaf.html')

@main.route('/dashboard')
@login_required
def dashboard():
    user_analyses = sorted(current_user.analyses, key=lambda x: x.date_created, reverse=True)
    return render_template('dashboard.html', analyses=user_analyses)




# --- Assistant Routes ---
@main.route('/assistant', defaults={'conversation_id': None})
@main.route('/assistant/<int:conversation_id>')
@login_required
def assistant(conversation_id):
    all_conversations = Conversation.query.filter_by(user_id=current_user.id).order_by(Conversation.date_created.desc()).all()
    active_conversation, messages = None, []
    if conversation_id:
        active_conversation = Conversation.query.get(conversation_id)
        if active_conversation and active_conversation.user_id == current_user.id:
            messages = sorted(active_conversation.messages, key=lambda x: x.date_created)
    return render_template('assistant.html', conversations=all_conversations, active_conversation=active_conversation, messages=messages)

@main.route('/assistant/new', methods=['GET'])
@login_required
def new_chat():
    new_convo = Conversation(user_id=current_user.id)
    db.session.add(new_convo)
    db.session.commit()
    return redirect(url_for('main.assistant', conversation_id=new_convo.id))

@main.route('/ask-assistant', methods=['POST'])
@login_required
def ask_assistant():
    data = request.json
    user_message, conversation_id = data.get('message'), data.get('conversation_id')
    if not user_message or not conversation_id:
        return jsonify({'reply': 'Missing message or conversation ID.'}), 400
    
    conversation = Conversation.query.get(conversation_id)
    if not conversation or conversation.user_id != current_user.id:
        return jsonify({'reply': 'Conversation not found.'}), 404

    new_user_message = ChatMessage(message=user_message, sender='user', conversation_id=conversation.id)
    db.session.add(new_user_message)
    if conversation.title == "New Chat":
        conversation.title = user_message[:50]
    db.session.commit()

    try:
        history = [{"role": "system", "content": "You are an expert agronomist named 'AgriBot'..."}]
        for msg in conversation.messages:
            history.append({"role": "user" if msg.sender == 'user' else "assistant", "content": msg.message})
        
        chat_completion = groq_client.chat.completions.create(messages=history, model="llama-3.1-8b-instant")
        ai_reply = chat_completion.choices[0].message.content
        
        new_ai_message = ChatMessage(message=ai_reply, sender='ai', conversation_id=conversation.id)
        db.session.add(new_ai_message)
        db.session.commit()
    except Exception as e:
        print(f"Groq API Error: {e}")
        ai_reply = "Sorry, I'm having trouble connecting to my knowledge base."
    
    return jsonify({'reply': ai_reply})

@main.route('/assistant/delete/<int:conversation_id>', methods=['POST'])
@login_required
def delete_chat(conversation_id):
    conversation = Conversation.query.get(conversation_id)
    if conversation and conversation.user_id == current_user.id:
        ChatMessage.query.filter_by(conversation_id=conversation.id).delete()
        db.session.delete(conversation)
        db.session.commit()
        flash('Chat deleted successfully.', 'success')
    else:
        flash('Conversation not found.', 'error')
    return redirect(url_for('main.assistant'))

@main.route('/guides')
@login_required
def guides():
    """Shows a grid of all available plant guides."""
    
    guide_dir = os.path.join(current_app.root_path, 'growth_guides')
    available_guides = []
    try:
        for f in os.listdir(guide_dir):
            if f.endswith('.json'):
                plant_name = f.replace('.json', '')
                display_name = plant_name.replace('_', ' ').title()
                available_guides.append({
                    'name': display_name,
                    'key': plant_name
                })
    except FileNotFoundError:
        flash("Growth guide directory not found.", "error")

    return render_template('guides.html', guides=available_guides)


@main.route('/guides/<plant_name>')
@login_required
def guide_detail(plant_name):
    """Shows the detailed growth guide for a specific plant."""
    guide_dir = os.path.join(current_app.root_path, 'growth_guides')
    json_path = os.path.join(guide_dir, f"{plant_name}.json")

    if not os.path.exists(json_path):
        flash("That growth guide does not exist.", "error")
        return redirect(url_for('main.guides'))

    with open(json_path, 'r') as f:
        guide_data = json.load(f)

    return render_template('guides_detail.html', guide=guide_data)


@main.route('/growth-predictor', methods=['GET', 'POST'])
@login_required
def growth_predictor():
    results = None
    if request.method == 'POST':
        plant_type = request.form.get('plant_type')
        sowing_date = request.form.get('sowing_date')
        
        stage, days = get_growth_stage(plant_type, sowing_date)
        
        results = {
            "plant_name": plant_type.title(),
            "stage": stage,
            "days": days
        }
    
    # Get a list of plants that we have specialist models for
    available_plants = list(SPECIALIST_CNN_MODELS.keys())
    return render_template('growth_predictor.html', results=results, plants=available_plants)