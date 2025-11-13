import io
import json
import logging
import os
import pickle
import random
import re
import sqlite3
import threading
import time
import uuid
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import pyttsx3
import simple_websocket
import spacy
import torch
from flasgger import Swagger
from flask import Flask, jsonify, request
from flask_cors import CORS
from flask_sock import Sock
from insightface.app import FaceAnalysis
from ollama import chat
from sentence_transformers import SentenceTransformer
from spacy.matcher import Matcher
from sqlalchemy import Column, Integer, Numeric, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker
from transformers import pipeline
from transformers.utils import is_flash_attn_2_available

cv2.ocl.setUseOpenCL(True)

# ----------------------- Flask App Setup -----------------------
app = Flask(__name__)
sock = Sock(app)
cors = CORS(app)
swagger = Swagger(app)

# Global session store and client set
sessions = {}
clients: set[simple_websocket.ws.Server] = set()
DB_PATH = os.path.join(os.path.dirname(__file__), "memories.sqlite")

log = logging.getLogger("werkzeug")
log.setLevel(logging.ERROR)


# ----------------------- Model and Vectorizer Loading -----------------------
def load_pickle_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)


cEXT = load_pickle_model("data/models/cEXT.p")
cNEU = load_pickle_model("data/models/cNEU.p")
cAGR = load_pickle_model("data/models/cAGR.p")
cCON = load_pickle_model("data/models/cCON.p")
cOPN = load_pickle_model("data/models/cOPN.p")
vectorizer_31 = load_pickle_model("data/models/vectorizer_31.p")
vectorizer_30 = load_pickle_model("data/models/vectorizer_30.p")

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# ----------------------- Database Setup -----------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                chat_session_id TEXT,
                text TEXT,
                embedding TEXT,
                entity TEXT,
                current_summary TEXT
            )
        """)
        conn.commit()


# ----------------------- Database Setup for Facial Recognition -----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "memories.sqlite")
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"
Base = declarative_base()
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
Session = sessionmaker(bind=engine)
db_session = Session()
nlp = spacy.load("en_core_web_sm")


class User(Base):
    __tablename__ = "user"
    id = Column(Integer, primary_key=True, autoincrement=True)
    openness = Column(Numeric, nullable=True)
    conscientiousness = Column(Numeric, nullable=True)
    extraversion = Column(Numeric, nullable=True)
    agreeableness = Column(Numeric, nullable=True)
    neuroticism = Column(Numeric, nullable=True)
    name = Column(String, nullable=True)
    nickname = Column(String, nullable=True)
    image = Column(String, nullable=True)
    preferences = Column(Text)


Base.metadata.create_all(engine)

# ----------------------- Facial Recognition Initialization -----------------------
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=5, refine_landmarks=True)

face_recognizer = FaceAnalysis(providers=["CPUExecutionProvider"])
face_recognizer.prepare(ctx_id=0, det_size=(640, 640))

current_speaker = None
preferences = None

# Load known faces from the database (images stored in "Data" folder inside the same directory)
known_faces = {}
users = db_session.query(User).all()
for user in users:
    if user.image:
        img_path = os.path.join(os.path.dirname(__file__), "Data", user.image)
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            faces = face_recognizer.get(img_rgb)
            if faces:
                known_faces[user.name] = faces[0].normed_embedding
            else:
                print(f"[WARNING] No face detected in image: {img_path}.")
        else:
            print(f"[WARNING] Image path does not exist: {img_path}.")

# Parameters for lip movement / speaking detection
lip_movement_threshold = 0.01
previous_lip_distance = {}
speaking_status = {}
last_speaking_time = {}
silent_threshold = 1.5


def calculate_lip_distance(landmarks):
    """Calculate the vertical distance between two key lip landmarks."""
    return abs(landmarks[13].y - landmarks[14].y)


def get_face_identity(face_embedding, threshold=0.6):
    """Return the identity of the face if similarity exceeds threshold."""
    if not known_faces:
        return None
    similarities = {name: np.dot(face_embedding, embedding) for name, embedding in known_faces.items()}
    best_match = max(similarities, key=similarities.get)
    if similarities[best_match] >= threshold:
        return best_match
    return None


# ----------------------- Face Recognition Loop (Active Speaker Logic) -----------------------
def face_recognition_loop(stop_event):
    global current_speaker, preferences
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print("[ERROR] Camera not accessible.")
        return

    # Dictionary to store previous lip distances keyed by face index
    prev_lip = {}

    while not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        scale_factor = 0.5
        small_frame = cv2.resize(frame, (0, 0), fx=scale_factor, fy=scale_factor)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_rec_results = face_recognizer.get(frame)
        results = face_mesh.process(rgb_small_frame)
        if not face_rec_results or not results.multi_face_landmarks:
            continue

        # Precompute mediapipe nose coordinates (vectorized)
        nose_coords = []
        for landmarks in results.multi_face_landmarks:
            nose = landmarks.landmark[1]
            # Scale normalized coordinates back to frame dimensions (after scale_factor)
            x = nose.x * frame.shape[1] * scale_factor
            y = nose.y * frame.shape[0] * scale_factor
            nose_coords.append(np.array([x, y]))
        nose_coords = np.array(nose_coords)  # Shape: (n, 2)

        # Dictionary to hold candidates: {identity: (movement_magnitude, face_object)}
        candidates = {}

        # Process each insightface detection and use vectorized distance calculation
        for idx, face in enumerate(face_rec_results):
            x, y, w, h = face.bbox  # Assuming bbox returns (x, y, width, height)
            face_center = np.array([x + w / 2, y + h / 2])

            # Compute distances between the face center and all mediapipe nose coordinates
            if nose_coords.size == 0:
                continue
            distances = np.linalg.norm(nose_coords - face_center, axis=1)
            best_idx = np.argmin(distances)
            best_landmarks = results.multi_face_landmarks[best_idx]

            # Calculate lip movement using the best matching landmarks
            lip_distance = calculate_lip_distance(best_landmarks.landmark)
            face_key = idx
            previous_distance = prev_lip.get(face_key, lip_distance)
            movement = abs(lip_distance - previous_distance)
            prev_lip[face_key] = lip_distance

            if movement > lip_movement_threshold:
                identity = get_face_identity(face.normed_embedding)
                if identity is not None:
                    # Only store the candidate if its movement is stronger than any previously seen for that identity
                    if identity not in candidates or movement > candidates[identity][0]:
                        candidates[identity] = (movement, face)

        # Choose the candidate with the highest lip movement magnitude, if any
        if candidates:
            chosen_identity = max(candidates.items(), key=lambda item: item[1][0])[0]
            if current_speaker != chosen_identity:
                current_speaker = chosen_identity
                print("Detected identity:", current_speaker)
                preferences = fetch_user_data()

        # Minimal sleep to reduce CPU usage without compromising responsiveness
        # time.sleep(0.03)

    cap.release()


# ----------------------- Additional Utility Functions -----------------------
def get_embedding(text):
    embedding = embedding_model.encode(text)
    return embedding.tolist()


def cosine_similarity(vec1, vec2):
    vec1 = np.array(vec1)
    vec2 = np.array(vec2)
    norm1, norm2 = np.linalg.norm(vec1), np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def transcribe_whisper(audio_recording: bytes, pipe):
    audio_file = io.BytesIO(audio_recording)
    audio_file.name = "audio.wav"

    outputs = pipe(
        audio_recording,
        chunk_length_s=10,
        batch_size=24,
        return_timestamps=False,
    )
    transcription = outputs["text"]

    print(f"Transcription segments: {transcription}")
    return transcription


# def transcribe_preview(session):
#     if session["audio_buffer"] is not None:
#         text = transcribe_whisper(session["audio_buffer"])
#         # send transcription
#         ws = session.get("websocket")
#         if ws:
#             message = {
#                 "event": "recognizing",
#                 "text": text,
#                 "language": session["language"]
#             }
#             ws.send(json.dumps(message))


def predict_personality(text: str) -> list[np.int32]:
    """Predict personality traits from text using preloaded classifiers and vectorizers.
    Returns a list: [EXT, NEU, AGR, CON, OPN].
    """
    sentences = re.split(r"(?<=[.!?]) +", text)
    text_vector_31 = vectorizer_31.transform(sentences)
    text_vector_30 = vectorizer_30.transform(sentences)
    ext = cEXT.predict(text_vector_31)
    neu = cNEU.predict(text_vector_30)
    agr = cAGR.predict(text_vector_31)
    con = cCON.predict(text_vector_31)
    opn = cOPN.predict(text_vector_31)
    return [ext[0], neu[0], agr[0], con[0], opn[0]]


def fetch_user_data():
    # Fetch User's preferences data based on identifcation
    q = db_session.query(User).filter_by(name=current_speaker).first()
    if q:
        print("Preferences: ", json.loads(q.preferences))
        return json.loads(q.preferences)
    else:
        return "No preferences for this user"


# ----------------------- Flask Endpoints -----------------------


@sock.route("/ws")
def websocket(ws):
    clients.add(ws)
    try:
        while True:
            message = ws.receive()
            if message is None:
                break
    finally:
        clients.remove(ws)


@app.route("/chats/<chat_session_id>/sessions", methods=["POST"])
def open_session(chat_session_id):
    global current_speaker
    print("=========OPEN SESSION")
    session_id = str(uuid.uuid4())
    body = request.get_json()
    if "language" not in body:
        return jsonify({"error": "Language not specified"}), 400
    # Start the face recognition thread (which prints active speakers)
    current_speaker = None
    stop_event = threading.Event()
    face_thread = threading.Thread(target=face_recognition_loop, args=(stop_event,), daemon=True)
    face_thread.start()
    sessions[session_id] = {
        "audio_buffer": None,
        "chatSessionId": chat_session_id,
        "language": body["language"],
        "websocket": None,
        "face_stop_event": stop_event,
        "face_thread": face_thread,
    }
    return jsonify({"session_id": session_id})


@app.route("/chats/<chat_session_id>/sessions/<session_id>/wav", methods=["POST"])
def upload_audio_chunk(chat_session_id, session_id):
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404

    audio_data = request.get_data()
    if sessions[session_id]["audio_buffer"] is not None:
        sessions[session_id]["audio_buffer"] += audio_data
    else:
        sessions[session_id]["audio_buffer"] = audio_data
    return jsonify({"status": "audio_chunk_received"})


def speak_greeting(speaker):
    """Runs text-to-speech in a separate thread."""

    GREETINGS = [
        "Give me a sec to think about that.",
        "Let me process that real quick.",
        "That's a good one! Let me think...",
        "Hmmm, give me a moment to think about it",
        "Just a moment, I'm working on it.",
        "Let me figure this out for you.",
        "Hold on, I'll get right back to you.",
        "One moment while I put this together.",
        "Let me take a quick look at that.",
        "Thinking hard on this one!",
        "Let me give this some thought.",
        "I'll need a second to sort this out.",
        "Just a moment while I analyze this.",
        "Let me put my thinking cap on!",
    ]

    if speaker:
        text = f"Hello {speaker}. {random.choice(GREETINGS)}"
    else:
        text = "Sorry, I couldn't recognize you. Give me a moment to process that."
    speak(text)


def de_emojify(text):
    regrex_pattern = re.compile(
        pattern="["
                "\U0001f600-\U0001f64f"  # emoticons
                "\U0001f300-\U0001f5ff"  # symbols & pictographs
                "\U0001f680-\U0001f6ff"  # transport & map symbols
                "\U0001f1e0-\U0001f1ff"  # flags (iOS)
                "]+",
        flags=re.UNICODE,
    )
    return regrex_pattern.sub(r"", text)


def speak(text):
    # Text to speech based on the response content
    engine = pyttsx3.init()  # Object creation
    engine.setProperty("rate", 190)
    engine.setProperty("volume", 0.8)
    engine.setProperty("voice", "com.apple.voice.compact.en-GB.Daniel")

    if engine._inLoop:
        engine.endLoop()

    engine.say(text)
    engine.runAndWait()


@app.route("/chats/<chat_session_id>/sessions/<session_id>", methods=["DELETE"])
def close_session(chat_session_id, session_id):
    global current_speaker
    print(">>> call close_session")
    if session_id not in sessions:
        return jsonify({"error": "Session not found"}), 404

    session = sessions[session_id]
    if session["audio_buffer"] is not None:
        # TODO preprocess audio/text, extract and save speaker identification

        model_size = "large-v3-turbo"
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        # Insanely Faster Whisper Speech to Text
        pipe = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-" + str(model_size),
            torch_dtype=torch.float16,
            device=device,
            model_kwargs={"attn_implementation": "flash_attention_2"}
            if is_flash_attn_2_available()
            else {"attn_implementation": "sdpa"},
        )

        threading.Thread(target=speak_greeting, args=(current_speaker,), daemon=True).start()

        transcription = transcribe_whisper(session["audio_buffer"], pipe)
        text = (str(*transcription) if isinstance(transcription, list) else str(transcription)).strip()
        predictions = predict_personality(text)
        print("Predicted personality traits:", predictions)
        df = pd.DataFrame({"r": predictions, "traits": ["EXT", "NEU", "AGR", "CON", "OPN"]})
        print("Preferences: ", preferences)
        message_content = (
                "You are a waiter advising talking to your customers. Answer the following in a maximum of 500 characters output: "
                + text
                # + ".Answer the users question. " + "the user is called" + str(current_speaker) + "Mention name if suitable. "
                + "Use information of the user's personality: "
                + str(df.to_string())
                + "If available, you can also use the user's preference to customize your answer. The preferences are listed: "
                + "User preferences"
                + str(preferences)
        )
        stream = chat(
            model="gemma3:1b",
            messages=[{"role": "user", "content": message_content}],
            stream=True,
        )

        response_content = ""
        for chunk in stream:
            chunk_text = chunk["message"]["content"]
            print(chunk_text, end="", flush=True)
            response_content += chunk_text

        threading.Thread(target=speak, args=(de_emojify(response_content),), daemon=True).start()

        # Send transcription and personality response via websocket if available
        ws = session.get("websocket")
        if ws:
            message = {
                "event": "recognized",
                "text": text,
                "language": session["language"],
            }
            ws.send(json.dumps(message))
        session["face_stop_event"].set()
        session["face_thread"].join()
        # TODO: Update user profile + send data to frontend2
        for client in clients:
            try:
                data: list[Any] = [prediction.item() for prediction in predictions]
                data.append("John")  # TODO: hardcoded customer name for now
                data.append(response_content)
                data.append(text)
                client.send(json.dumps(data))
            except Exception as e:
                print(e)
                pass
    # Stop the face recognition thread
    session["face_stop_event"].set()
    session["face_thread"].join()
    # Reset global current speaker when the session ends
    current_speaker = None

    sessions.pop(session_id, None)
    return jsonify({"status": "session_closed"})


@sock.route("/ws/chats/<chat_session_id>/sessions/<session_id>")
def speech_socket(ws, chat_session_id, session_id):
    if session_id not in sessions:
        ws.send(json.dumps({"error": "Session not found"}))
        return
    sessions[session_id]["websocket"] = ws

    while True:
        msg = ws.receive()
        if msg is None:
            break


def summarize_text(previous_summary, new_messages):
    """Generate a concise updated summary based on the previous summary and new messages."""
    new_content = " ".join([msg["text"] for msg in new_messages if msg.get("text")])
    prompt = f"Previous summary: {previous_summary}\nNew messages: {new_content}\nGenerate an updated concise summary:"
    response = chat(model="gemma3:1b", messages=[{"role": "user", "content": prompt}])
    return response.get("message", {}).get("content", previous_summary)  # Fallback to previous summary


def update_user_profile(preferences_data):
    """Update the user record in the SQLite database for the current speaker.
    Only the 'preferences' JSON column is updated based on the recognized speaker's name.
    If no speaker is recognized, the function does nothing.
    """
    global current_speaker
    if not current_speaker or current_speaker == "Unknown":
        print("No valid current speaker recognized; skipping update.")
        return

    print("[INFO] current_speaker: ", current_speaker)
    preferences_json = json.dumps(preferences_data)

    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    # Update based on the recognized user's name
    query = "UPDATE user SET preferences = ? WHERE name = ?"
    cursor.execute(query, (preferences_json, current_speaker))
    conn.commit()
    conn.close()


matcher = Matcher(nlp.vocab)
_PATTERNS = [
    ("DIET_VEGAN", [{"LOWER": "vegan"}]),
    ("DIET_VEGETARIAN", [{"LOWER": "vegetarian"}]),
    ("DIET_PESCATARIAN", [{"LOWER": "pescatarian"}]),
    ("DIET_OMNIVORE", [{"LOWER": "omnivore"}]),
    ("ALLERGY_NUTS", [{"LOWER": "nuts"}]),
    ("ALLERGY_DAIRY", [{"LOWER": "dairy"}]),
    ("ALLERGY_GLUTEN", [{"LOWER": "gluten"}]),
    ("ALLERGY_SHELLFISH", [{"LOWER": "shellfish"}]),
]
for label, pattern in _PATTERNS:
    matcher.add(label, [pattern])


def process_chat_history(chat_text):
    """Extract user preferences using a dictionary-based approach with hardcoded trigger words."""
    trigger_words = {
        "diet": {"vegan", "vegetarian", "pescatarian", "omnivore", "keto", "paleo"},
        "allergies": {"nuts", "gluten", "dairy", "shellfish", "eggs", "soy"},
        "food_preference": {"pizza", "pasta", "sushi", "burger", "salad", "steak"},
        "drink_preference": {"coffee", "tea", "water", "juice", "soda", "beer", "wine"},
        "hobbies": {"reading", "hiking", "gaming", "cooking", "traveling", "cycling"}
    }

    preferences = {
        "diet": None,
        "allergies": [],
        "food_preference": [],
        "drink_preference": [],
        "hobbies": []
    }

    words = chat_text.lower().split()
    for word in words:
        for category, triggers in trigger_words.items():
            if word in triggers:
                if category == "diet":
                    preferences[category] = word
                else:
                    preferences[category].append(word)

    print("[INFO] Extracted preferences:", preferences)
    return preferences


def store_memories(chat_session_id, chat_history):
    global current_speaker
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()

        # --- Memory Storage Section ---
        all_id_rows = c.execute("SELECT id FROM memories").fetchall()
        all_ids = {row[0] for row in all_id_rows}
        current_chats = [msg for msg in chat_history if msg["id"] not in all_ids]

        if not current_chats:
            return

        last_summary_row = c.execute(
            "SELECT current_summary FROM memories WHERE chat_session_id = ? ORDER BY id DESC LIMIT 1",
            (chat_session_id,),
        ).fetchone()
        last_summary = last_summary_row[0] if last_summary_row else ""

        new_summary = summarize_text(last_summary, current_chats)

        for message in current_chats:
            text = message.get("text", "").strip()
            if not text:
                continue
            embedding_str = json.dumps(get_embedding(text))
            c.execute(
                "INSERT INTO memories (id, chat_session_id, text, embedding, entity, current_summary) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (message["id"], chat_session_id, text, embedding_str, message["type"], new_summary),
            )

        # --- User Profile Update Section ---
        conversation_text = " ".join(msg.get("text", "").strip() for msg in chat_history if msg.get("text", "").strip())
        preferences = process_chat_history(conversation_text)
        preferences_json = json.dumps(preferences)

        # If a recognized speaker is available, update by their name; else, use chat_session_id
        if current_speaker is not None and current_speaker != "Unknown":
            update_query = "UPDATE user SET preferences = ? WHERE name = ?"
            c.execute(update_query, (str(preferences_json), str(current_speaker)))

        conn.commit()


@app.route("/chats/<chat_session_id>/set-memories", methods=["POST"])
def set_memories(chat_session_id):
    """Receive chat messages, store them asynchronously, process the text with spaCy,
    and update the user record in the SQLite database.
    """
    chat_history = request.get_json()

    # Process and update in a background thread for speed
    threading.Thread(target=store_memories, args=(chat_session_id, chat_history)).start()

    return jsonify({"success": "1"})


@app.route("/chats/<chat_session_id>/get-memories", methods=["GET"])
def get_memories(chat_session_id):
    """Retrieve stored memories for a specific chat session.
    Optionally filter memories based on a query parameter using cosine similarity.
    """
    query_text = request.args.get("query", None)
    with sqlite3.connect(DB_PATH) as conn:
        c = conn.cursor()
        c.execute("SELECT text, embedding, entity FROM memories WHERE chat_session_id = ?", (chat_session_id,))
        rows = c.fetchall()

    if not rows:
        return jsonify({"memories": "<empty>"})

    memories = []
    if query_text:
        query_embedding = get_embedding(query_text)
        for text, emb_str, _ in rows:
            emb = json.loads(emb_str)
            similarity = cosine_similarity(query_embedding, emb)
            memories.append({"text": text, "similarity": similarity})
        memories = sorted(memories, key=lambda x: x["similarity"], reverse=True)[:3]
    else:
        memories = [{"text": row[0]} for row in rows]

    print(f"{chat_session_id}: Retrieved {len(memories)} memories.")
    return jsonify({"memories": "".join([m["text"] for m in memories])})


# ----------------------- Application Startup -----------------------

if __name__ == "__main__":
    init_db()
    app.run(debug=True, host="0.0.0.0", port=5000)
