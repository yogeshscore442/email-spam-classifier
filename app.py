import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import string

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

st.set_page_config(page_title="Email Spam Classifier", page_icon="📧", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css?family=Outfit:300,400,700');
@import url('https://cdnjs.cloudflare.com/ajax/libs/animate.css/4.1.1/animate.min.css');

html, body, [class*="css"] {
    font-family: 'Outfit', sans-serif !important;
}

/* Professional Animated Moving Background */
.stApp {
    background: linear-gradient(-45deg, #0f172a, #2a1238, #0f172a, #1a1b4b) !important;
    background-size: 400% 400% !important;
    animation: gradientBG 12s ease infinite !important;
    background-attachment: fixed !important;
}

@keyframes gradientBG {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Make sure Streamlit main containers are transparent so the gradient shows */
.stAppHeader, .stMainBlockContainer, [data-testid="stAppViewBlockContainer"] {
    background: transparent !important;
}

/* Gradient Text for Headers (Pink, Violet, Rose) */
h1, h2, h3, h4, h5, h6 {
    background: linear-gradient(135deg, #FF6B81, #E84393, #8A2BE2) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    color: transparent !important;
    text-shadow: none !important;
}

/* General Text */
p, span, label, li {
    color: #e2e8f0 !important; 
    text-shadow: none !important;
}

/* 3D Tabs Effect (Prediction and Visualizations Buttons) */
div.stTabs [data-baseweb="tab-list"] {
    gap: 20px;
    background-color: transparent;
    perspective: 1000px;
    padding-bottom: 20px;
    justify-content: center;
}
div.stTabs [data-baseweb="tab"] {
    background: rgba(30, 41, 59, 0.7) !important;
    border-radius: 50px !important;
    border: 2px solid rgba(255,255,255,0.1) !important;
    padding: 12px 40px !important;
    color: #94a3b8 !important; 
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 2px;
    transition: all 0.3s ease;
    backdrop-filter: blur(10px);
}
div.stTabs [data-baseweb="tab"]:hover {
    background: rgba(30, 41, 59, 0.9) !important;
    border: 2px solid rgba(232, 67, 147, 0.5) !important;
    transform: translateY(-5px);
    color: #E84393 !important;
}
div.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #FF6B81, #E84393, #8A2BE2) !important;
    color: #ffffff !important;
    border: none !important;
    transform: scale(1.05);
    box-shadow: 0 10px 25px rgba(232, 67, 147, 0.4) !important;
}

/* Text Area */
.stTextArea textarea {
    background-color: rgba(30, 41, 59, 0.7) !important;
    border: 2px solid rgba(255,255,255,0.1) !important;
    color: #f8fafc !important;
    border-radius: 12px;
    font-size: 1.1rem;
    padding: 15px;
    transition: all 0.4s ease;
    backdrop-filter: blur(5px);
}
.stTextArea textarea::placeholder {
    color: #64748b !important;
}
.stTextArea textarea:focus {
    border-color: #E84393 !important;
    box-shadow: 0 0 20px rgba(232, 67, 147, 0.3) !important;
    transform: scale(1.01);
    background-color: rgba(30, 41, 59, 0.9) !important;
}

/* Make the button container center-aligned */
.stButton {
    display: flex;
    justify-content: center;
    margin-top: 20px;
    margin-bottom: 20px;
}

/* Primary Predict Button - Gradient Combination */
.stButton>button {
    background: linear-gradient(135deg, #FF6B81, #E84393, #8A2BE2) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 50px !important;
    padding: 1rem 4rem !important;
    font-size: 1.5rem !important;
    font-weight: 800 !important;
    text-transform: uppercase;
    letter-spacing: 3px;
    transition: all 0.3s ease !important;
    box-shadow: 0 6px 20px rgba(232, 67, 147, 0.4) !important;
}
.stButton>button:hover {
    box-shadow: 0 10px 30px rgba(232, 67, 147, 0.7) !important;
    transform: translateY(-2px) scale(1.02);
    color: #ffffff !important;
}
.stButton>button:active {
    transform: translateY(1px) scale(0.98);
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    try:
        tfidf = joblib.load('vectorizer.pkl')
        model = joblib.load('model.pkl')
        return tfidf, model
    except FileNotFoundError:
        return None, None

tfidf, model = load_models()

if model is None:
    st.error("Model or vectorizer not found. Please train the model first by running `train_model.py`.")
    st.stop()

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

def predict_spam(text):
    processed = preprocess_text(text)
    vectorized = tfidf.transform([processed]).toarray()
    prediction = model.predict(vectorized)[0]
    
    try:
        prob = model.predict_proba(vectorized)[0]
    except AttributeError:
        prob = None
        
    return prediction, prob

st.markdown("""
<br><br>
""", unsafe_allow_html=True)

import os
import base64

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

logo_path = r"C:\Users\YOGESH\.gemini\antigravity\brain\7be081e1-6212-44b4-a156-25aea6433cea\spamzero_logo_1774102607017.png"
logo_html = ""
if os.path.exists(logo_path):
    logo_base64 = get_base64_of_bin_file(logo_path)
    logo_html = f'<img src="data:image/png;base64,{logo_base64}" style="width: 70px; height: 70px; vertical-align: middle; margin-right: 15px; border-radius: 12px; box-shadow: 0 4px 15px rgba(255, 255, 255, 0.4);">'

st.markdown(f"""
    <div style="text-align: center; padding: 10px 0; animation: fadeInDown 1s;">
        <h1 style="font-size: 3.5rem; text-transform: uppercase; letter-spacing: 4px; font-weight: 800; margin-bottom: 0; display: flex; justify-content: center; align-items: center;">
            {logo_html}SPAM <span style="margin-left: 10px;">ZERO</span>
        </h1>
        <p style="font-size: 1.2rem; letter-spacing: 2px; margin-bottom: 25px; margin-top: 10px;">Premium Email & SMS Classifier</p>
    </div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Visualizations"])

with tab1:
    st.markdown("""
    This app classifies messages as **Spam** or **Ham** (Not Spam) using NLP and Machine Learning.
    Enter a message below and click 'Predict' to see the result!
    """)
    
    user_input = st.text_area("Enter your message:", height=150, placeholder="e.g. Congratulations! You've won a $1000 gift card...")
    
    if st.button("Predict", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter a valid message.")
        else:
            with st.spinner("Classifying..."):
                prediction, prob = predict_spam(user_input)
                
                st.divider()
                if prediction == 1:
                    st.markdown("""
                        <div class="animate__animated animate__zoomIn animate__faster" style="background: linear-gradient(135deg, #ef4444, #991b1b); padding: 22px; border-radius: 15px; text-align: center; box-shadow: 0 10px 30px rgba(239, 68, 68, 0.4); border: 2px solid rgba(255,255,255,0.15);">
                            <div style="font-size: 1.8rem; font-weight: 800; color: #ffffff !important; text-shadow: 1px 1px 4px rgba(0,0,0,0.6); letter-spacing: 1.5px; margin-bottom: 5px;">🚨 PREDICTION: SPAM 🚨</div>
                            <div style="color: rgba(255,255,255,0.9) !important; font-weight: 600; font-size: 1.05rem;">This looks like a risky or promotional message.</div>
                        </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                        <div class="animate__animated animate__zoomIn animate__faster" style="background: linear-gradient(135deg, #10b981, #047857); padding: 22px; border-radius: 15px; text-align: center; box-shadow: 0 10px 30px rgba(16, 185, 129, 0.4); border: 2px solid rgba(255,255,255,0.15);">
                            <div style="font-size: 1.8rem; font-weight: 800; color: #ffffff !important; text-shadow: 1px 1px 4px rgba(0,0,0,0.6); letter-spacing: 1.5px; margin-bottom: 5px;">✅ PREDICTION: HAM ✅</div>
                            <div style="color: rgba(255,255,255,0.9) !important; font-weight: 600; font-size: 1.05rem;">This is a safe, normal message.</div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                if prob is not None:
                    st.markdown(f"""
                    <div class="animate__animated animate__fadeInUp animate__faster" style="margin-top: 25px; background: rgba(15, 23, 42, 0.9); padding: 25px; border-radius: 15px; border: 1px solid rgba(255,255,255,0.1); border-top: 4px solid #8A2BE2; box-shadow: 0 8px 25px rgba(0,0,0,0.4);">
                        <div style="font-size: 1.25rem; font-weight: 800; color: #ffffff !important; margin-bottom: 20px; text-transform: uppercase; letter-spacing: 1px;">📊 Confidence Scores</div>
                        <div style="display: flex; flex-direction: column; gap: 15px;">
                            <div style="display: flex; align-items: center; justify-content: space-between; background: rgba(255,255,255,0.03); padding: 12px 18px; border-radius: 10px; border: 1px solid rgba(16, 185, 129, 0.2);">
                                <div style="display: flex; align-items: center; gap: 12px;">
                                    <div style="width: 14px; height: 14px; border-radius: 50%; background-color: #10b981; box-shadow: 0 0 12px rgba(16, 185, 129, 0.8);"></div>
                                    <span style="color: #e2e8f0 !important; font-weight: 700; font-size: 1.15rem;">Safe (Ham)</span>
                                </div>
                                <span style="color: #10b981 !important; font-weight: 800; font-size: 1.25rem;">{prob[0]*100:.2f}%</span>
                            </div>
                            <div style="display: flex; align-items: center; justify-content: space-between; background: rgba(255,255,255,0.03); padding: 12px 18px; border-radius: 10px; border: 1px solid rgba(239, 68, 68, 0.2);">
                                <div style="display: flex; align-items: center; gap: 12px;">
                                    <div style="width: 14px; height: 14px; border-radius: 50%; background-color: #ef4444; box-shadow: 0 0 12px rgba(239, 68, 68, 0.8);"></div>
                                    <span style="color: #e2e8f0 !important; font-weight: 700; font-size: 1.15rem;">Spam (Danger)</span>
                                </div>
                                <span style="color: #ef4444 !important; font-weight: 800; font-size: 1.25rem;">{prob[1]*100:.2f}%</span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

with tab2:
    st.markdown("""
        <div style="background: rgba(30, 41, 59, 0.4); padding: 20px; border-radius: 15px; margin-bottom: 30px; border: 1px solid rgba(255,255,255,0.05);">
            <h2 style='text-align: center; margin-bottom: 0;'>📈 Model Insights Dashboard</h2>
            <p style='text-align: center; color: #94a3b8 !important; margin-top: 10px;'>Explore the dataset distribution, model confusion matrices, and the hidden NLP keywords shaping our predictions.</p>
        </div>
    """, unsafe_allow_html=True)
    
    colA, colB = st.columns(2)
    with colA:
        st.markdown("<h3 style='text-align: center;'>📊 Class Distribution</h3>", unsafe_allow_html=True)
        if os.path.exists("visualizations/class_distribution.png"):
            st.image("visualizations/class_distribution.png", use_container_width=True)
            
    with colB:
        st.markdown("<h3 style='text-align: center;'>🧠 Confusion Matrix</h3>", unsafe_allow_html=True)
        if os.path.exists("visualizations/cm_TunedLogisticRegression.png"):
             st.image("visualizations/cm_TunedLogisticRegression.png", use_container_width=True)
        elif os.path.exists("visualizations/cm_LogisticRegression.png"):
             st.image("visualizations/cm_LogisticRegression.png", use_container_width=True)
        elif os.path.exists("visualizations/cm_NaiveBayes.png"):
             st.image("visualizations/cm_NaiveBayes.png", use_container_width=True)

    st.divider()
    
    st.markdown("""
        <div style="background: rgba(30, 41, 59, 0.4); padding: 15px; border-radius: 15px; margin-bottom: 20px; border: 1px solid rgba(255,255,255,0.05);">
            <h3 style='text-align: center; margin:0;'>☁️ Most Frequent Keywords</h3>
        </div>
    """, unsafe_allow_html=True)
    
    colC, colD = st.columns(2)
    with colC:
        if os.path.exists("visualizations/spam_wordcloud.png"):
            st.image("visualizations/spam_wordcloud.png", caption="Spam Keywords", use_container_width=True)
    with colD:
        if os.path.exists("visualizations/ham_wordcloud.png"):
            st.image("visualizations/ham_wordcloud.png", caption="Ham Keywords", use_container_width=True)
