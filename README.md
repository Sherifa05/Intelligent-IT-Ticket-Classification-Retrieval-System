# TechSupportIQ  
**Intelligent IT Ticket Classification & Retrieval System (CBR + RNN)**

TechSupportIQ is an end-to-end intelligent helpdesk system that combines **Case-Based Reasoning (CBR)** with a **Recurrent Neural Network (RNN)** to support IT ticket similarity search, automated queue classification, and continuous knowledge-base growth.  
The system is delivered through an interactive **Streamlit web application** and supports **model training, inference, feedback collection, and dataset evolution**.

---

## 🚀 Features

### 🔹 Case-Based Reasoning (CBR)
- Semantic similarity search for IT support tickets
- Hybrid document representation:
  - **TF-IDF vectors**
  - **Word2Vec averaged embeddings**
- Cosine similarity–based retrieval
- Top-K most similar historical tickets returned with:
  - Subject
  - Body
  - Answer
  - Queue
  - Similarity score

### 🔹 Deep Learning Queue Classification
- **LSTM-based RNN classifier** for automatic ticket queue prediction
- Train and evaluate models directly from the Streamlit UI
- Model persistence (save & load)
- Confidence scores and top-3 queue predictions

### 🔹 Multilingual Text Processing
- Language-aware stopword removal:
  - English
  - German
- Robust text cleaning and normalization
- Duplicate removal and missing-value handling

### 🔹 Feedback & Continuous Learning
- User feedback system:
  - 👍 Helpful result logging
  - 👎 Add new unseen cases

### 🔹 Visualization
- Ticket distribution by queue
- Training accuracy and loss curves

---


---

## 📦 Tech Stack

### Programming & Frameworks
- Python 3
- Streamlit

### NLP & Machine Learning
- NLTK
- Gensim (Word2Vec)
- Scikit-learn
- TensorFlow / Keras

### Data Processing & Visualization
- Pandas
- NumPy
- SciPy
- Matplotlib

---

## ▶️ How to Run

### 1️⃣ Install Dependencies
```bash
pip install streamlit pandas numpy nltk gensim scikit-learn tensorflow matplotlib scipy

```
### 2️⃣ Run the Application
```bash
streamlit run app.py
