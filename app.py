# --------------------------------------------------------------
# TechSupportIQ — Full App (CBR + RNN training)
# Streamlit GUI for IT Ticket Classification & CBR Search
# --------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer as KerasTokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
import os

# --------------------------------------------------------------
# NLTK Setup
# --------------------------------------------------------------
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Streamlit page settings
st.set_page_config(layout="wide", page_title="TechSupportIQ — Full App (RNN + CBR)")

st.title("TechSupportIQ — Full App (RNN training included)")

# --------------------------------------------------------------
# Sidebar — File input + settings
# --------------------------------------------------------------
st.sidebar.header("Data Input & Options")

# User uploads custom dataset
uploaded_file = st.sidebar.file_uploader("Upload CSV dataset", type=["csv"])

use_local_path = False
local_default_path = r"C:\Users\ASUS\Desktop\IntelligentProject\dataset-tickets-multi-lang-4-20k.csv"

# If no upload → allow using default local dataset
if uploaded_file is None:
    st.sidebar.write("No upload detected.")
    use_local_path = st.sidebar.checkbox("Use local default CSV", value=True)

# Create folder to save model + tokenizer
MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "rnn_queue_classifier.h5")
TOKENIZER_PATH = os.path.join(MODEL_DIR, "keras_tokenizer.pkl")
LABELENC_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

# --------------------------------------------------------------
# Load dataset 
# --------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_df(uploaded_file, use_local_path):
    """Load CSV from upload or from local path."""
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    elif use_local_path:
        return pd.read_csv(local_default_path)
    return None

df = load_df(uploaded_file, use_local_path)

if df is None:
    st.error("No dataset provided. Upload a CSV or enable use_local_path.")
    st.stop()

st.sidebar.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# --------------------------------------------------------------
# Dataset preview
# --------------------------------------------------------------
st.subheader("Dataset preview")
st.dataframe(df.head(6))
st.write("Columns & datatypes:")
st.write(df.dtypes)

# --------------------------------------------------------------
# Preprocessing step
# --------------------------------------------------------------
@st.cache_data(show_spinner=False)
def preprocess_df(df):
    """
    Clean, normalize, remove duplicates, remove stopwords,
    and combine subject+body into a single text field.
    """
    df = df.copy()

    # Lower-case & strip column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Ensure required columns exist
    for col in ['subject', 'body', 'answer', 'language', 'queue']:
        if col not in df.columns:
            df[col] = ""

    # Remove duplicates and missing subject/body rows
    df = df.drop_duplicates(subset=['subject', 'body'])
    df = df.dropna(subset=['subject', 'body'])

    # Replace missing queue with generic label
    df['queue'] = df['queue'].fillna('general inquiry')

    # Basic cleaning (remove non-alphanumeric)
    def clean(x):
        return re.sub(r'[^a-zA-Z0-9\s]', ' ', str(x)).strip()

    df['subject'] = df['subject'].apply(clean).str.lower()
    df['body'] = df['body'].apply(clean).str.lower()
    df['answer'] = df['answer'].apply(clean).str.lower()

    # English + German stopwords
    stop_en = set(stopwords.words('english'))
    stop_de = set(stopwords.words('german'))

    # Combine columns & remove stopwords
    def combine(row):
        txt = (row.get('subject', '') or '') + " " + (row.get('body', '') or '')
        lang = str(row.get('language', '')).lower()
        tokens = txt.split()

        # Remove language-based stopwords
        if lang.startswith('de'):
            tokens = [t for t in tokens if t not in stop_de]
        else:
            tokens = [t for t in tokens if t not in stop_en]

        return " ".join(tokens)

    df['text'] = df.apply(combine, axis=1)
    return df

with st.spinner("Preprocessing..."):
    df = preprocess_df(df)

st.success("Preprocessing done.")
st.dataframe(df[['subject', 'body', 'text', 'queue']].head(6))

# --------------------------------------------------------------
# Visualization — queue distribution
# --------------------------------------------------------------
st.subheader("Ticket distribution by queue")
queue_counts = df['queue'].value_counts()

fig2, ax2 = plt.subplots(figsize=(8,4))
queue_counts.plot(kind='bar', ax=ax2)
ax2.set_xlabel("Queue")
ax2.set_ylabel("Number of Tickets")
plt.xticks(rotation=45)
st.pyplot(fig2)

# --------------------------------------------------------------
# TF-IDF + Word2Vec (cached)
# --------------------------------------------------------------
st.subheader("Building TF-IDF + Word2Vec (cached)")

@st.cache_resource
def build_models_and_matrices(texts):
    """Build TF-IDF and Word2Vec and stack both vectors."""

    # ---- TF-IDF ----
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000)
    tfidf_vectors = tfidf.fit_transform(texts)

    # ---- Word2Vec ----
    tokenized = [word_tokenize(t) for t in texts]
    w2v = Word2Vec(sentences=tokenized, vector_size=150, window=5, min_count=2, workers=4)

    # Average embedding per document
    def avg_emb(text):
        toks = word_tokenize(text)
        vecs = [w2v.wv[t] for t in toks if t in w2v.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(w2v.vector_size)

    emb_matrix = np.vstack([avg_emb(t) for t in texts])
    emb_sparse = csr_matrix(emb_matrix)

    # Combined TF-IDF + W2V
    combined = hstack([tfidf_vectors, emb_sparse], format='csr')

    return tfidf, w2v, tfidf_vectors, emb_matrix, combined

with st.spinner("Training TF-IDF & Word2Vec..."):
    tfidf, w2v_model, tfidf_vectors, emb_matrix, combined_matrix = build_models_and_matrices(df['text'].tolist())

st.success("TF-IDF & Word2Vec ready.")
st.write(f"TF-IDF shape: {tfidf_vectors.shape}, Embedding shape: {emb_matrix.shape}")

# --------------------------------------------------------------
# CBR — Top similar tickets
# --------------------------------------------------------------
st.subheader("Case-Based Reasoning — Search similar tickets")

query = st.text_input("Describe the issue", value="")
top_k = st.slider("Top K results", 1, 10, 3)

if st.button("Find similar tickets"):

    if not query.strip():
        st.warning("Please enter a query.")
    else:
        # Convert query → TF-IDF
        q_tfidf = tfidf.transform([query])

        # Convert query → Word2Vec avg
        def query_avg_emb(text):
            toks = word_tokenize(text)
            vecs = [w2v_model.wv[w] for w in toks if w in w2v_model.wv]
            return np.mean(vecs, axis=0) if vecs else np.zeros(w2v_model.vector_size)

        q_emb = query_avg_emb(query).reshape(1, -1)
        q_emb_sparse = csr_matrix(q_emb)

        # Combined vector
        q_combined = hstack([q_tfidf, q_emb_sparse], format='csr')

        # Cosine similarity
        sims = cosine_similarity(q_combined, combined_matrix)[0]
        df['similarity'] = sims

        # Top-k similar records
        top_df = df.sort_values('similarity', ascending=False).head(top_k).reset_index(drop=True)

        st.write("Top similar tickets:")
        st.dataframe(top_df[['subject', 'body', 'answer', 'queue', 'similarity']])

        # Save to session for later prediction/feedback
        st.session_state.last_results = top_df
        st.session_state.last_query = query

        if "feedback_log" not in st.session_state:
            st.session_state.feedback_log = []

# --------------------------------------------------------------
# Feedback system
# --------------------------------------------------------------
st.subheader("Feedback")

if "last_results" not in st.session_state:
    st.info("Run a CBR search first.")
else:
    top_df = st.session_state.last_results
    last_query = st.session_state.last_query

    colA, colB = st.columns(2)

    # --- Positive feedback ---
    if colA.button("👍 This was helpful"):
        fb = {
            "query": last_query,
            "chosen_subject": top_df.loc[0, "subject"],
            "chosen_body": top_df.loc[0, "body"],
            "chosen_answer": top_df.loc[0, "answer"],
            "similarity": float(top_df.loc[0, "similarity"]),
            "feedback": "helpful"
        }
        st.session_state.feedback_log.append(fb)
        st.success("Thanks! Feedback recorded.")

    # --- Negative feedback → add new case ---
    if colB.button("👎 Not helpful — Add as NEW case"):
        new_case = {
            "subject": last_query,
            "body": last_query,
            "answer": "unresolved",
            "language": "unknown",
            "queue": "unclassified"
        }
        df.loc[len(df)] = new_case
        st.warning("Case added (in memory only).")
        st.info("Export CSV if you want to save permanently.")

    # --- Feedback history table ---
    st.write("### Feedback history")
    st.dataframe(pd.DataFrame(st.session_state.feedback_log))

    # Export updated df
    if st.button("Export updated dataset to CSV"):
        tmp_path = "updated_casebase.csv"
        df.to_csv(tmp_path, index=False)
        st.success(f"Saved to {tmp_path}")

# --------------------------------------------------------------
# RNN training controls
# --------------------------------------------------------------
st.subheader("RNN Queue Classifier (Train or Load Saved Model)")

col1, col2, col3 = st.columns(3)
with col1:
    epochs = st.number_input("Epochs", 1, 50, 10)
with col2:
    batch_size = st.selectbox("Batch size", [16, 32, 64, 128], index=1)
with col3:
    max_words = st.number_input("Max vocab size", 2000, 50000, 10000, step=1000)

max_len = st.number_input("Max sequence length", 20, 500, 100, step=10)

use_saved = st.checkbox("Load saved model if available", value=True)
train_now = st.button("Train RNN model now")

# --------------------------------------------------------------
# Prepare data for RNN
# --------------------------------------------------------------
@st.cache_resource
def prepare_rnn_inputs(texts, queues, max_words, max_len):
    """
    Tokenizes body text, converts to padded sequences,
    encodes labels.
    """
    kt = KerasTokenizer(num_words=max_words, oov_token="<OOV>")
    kt.fit_on_texts(texts)

    seqs = kt.texts_to_sequences(texts)
    padded = pad_sequences(seqs, maxlen=max_len, padding='post', truncating='post')

    le = LabelEncoder()
    y_int = le.fit_transform(queues)

    return kt, padded, y_int, le

with st.spinner("Preparing RNN inputs..."):
    keras_tokenizer, padded_sequences, y_int, label_encoder = prepare_rnn_inputs(
        df['body'].astype(str).tolist(),
        df['queue'].tolist(),
        max_words, max_len
    )

st.success("RNN inputs ready.")

vocab_size = min(max_words, len(keras_tokenizer.word_index) + 1)
num_classes = len(np.unique(y_int))

st.write(f"Vocabulary size: {vocab_size}")
st.write(f"Number of classes: {num_classes}")

# --------------------------------------------------------------
# Load saved model if available
# --------------------------------------------------------------
if use_saved and os.path.exists(MODEL_PATH) and "model" not in st.session_state and not train_now:
    try:
        st.session_state.model = load_model(MODEL_PATH)
        st.success("Loaded saved RNN model.")
    except Exception as e:
        st.error(f"Error loading model: {e}")

# --------------------------------------------------------------
# RNN Training
# --------------------------------------------------------------
if train_now:
    st.info("Training RNN — please wait...")

    # Split train/test
    X_train, X_test, y_train_int, y_test_int = train_test_split(
        padded_sequences, y_int, test_size=0.2, random_state=42, stratify=y_int
    )

    y_train = to_categorical(y_train_int, num_classes=num_classes)
    y_test = to_categorical(y_test_int, num_classes=num_classes)

    # Build model
    embed_dim = 128
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embed_dim, input_length=max_len))
    model.add(LSTM(128, return_sequences=True))
    model.add(Dropout(0.4))
    model.add(LSTM(32))
    model.add(Dropout(0.4))
    model.add(Dense(num_classes, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Print model summary
    model.summary(print_fn=lambda s: st.text(s))

    # Callbacks
    checkpoint_path = os.path.join(MODEL_DIR, "tmp_best_model.h5")
    es = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
    mc = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True)

    # Train
    with st.spinner("Training in progress..."):
        history = model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=[es, mc],
            verbose=1
        )

    # Load best model
    if os.path.exists(checkpoint_path):
        model = load_model(checkpoint_path)

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    st.success(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.4f}")

    # Save final model
    try:
        model.save(MODEL_PATH)
        st.session_state.model = model
        st.success(f"Model saved to: {MODEL_PATH}")
    except Exception as e:
        st.error(f"Save failed: {e}")

    # Plot training history
    try:
        fig_hist, ax_hist = plt.subplots(1, 2, figsize=(12, 4))
        ax_hist[0].plot(history.history['accuracy'], label='train_acc')
        ax_hist[0].plot(history.history['val_accuracy'], label='val_acc')
        ax_hist[0].set_title('Accuracy')
        ax_hist[0].legend()

        ax_hist[1].plot(history.history['loss'], label='train_loss')
        ax_hist[1].plot(history.history['val_loss'], label='val_loss')
        ax_hist[1].set_title('Loss')
        ax_hist[1].legend()

        st.pyplot(fig_hist)
    except:
        pass

# --------------------------------------------------------------
# RNN Prediction
# --------------------------------------------------------------
if "model" in st.session_state:
    st.subheader("RNN Prediction on Query")

    if st.button("Predict queue with RNN"):
        if "last_query" not in st.session_state:
            st.warning("Run a CBR search first.")
        else:
            q = st.session_state.last_query

            seq = keras_tokenizer.texts_to_sequences([q])
            pad = pad_sequences(seq, maxlen=max_len, padding='post', truncating='post')

            probs = st.session_state.model.predict(pad)[0]
            top_idx = np.argmax(probs)

            # Decode label
            pred_queue = label_encoder.inverse_transform([top_idx])[0]

            st.write(f"Predicted queue: **{pred_queue}** (confidence {probs[top_idx]:.3f})")

            # Top 3 predictions
            top3_idx = probs.argsort()[::-1][:3]
            top3 = [(label_encoder.inverse_transform([i])[0], float(probs[i]))
                    for i in top3_idx]

            st.write("Top 3 predictions:")
            st.write(top3)
else:
    st.info("RNN model not trained/loaded yet.")

# --------------------------------------------------------------
# END OF APP
# --------------------------------------------------------------
st.info("App complete — CBR search + RNN prediction ready.")
