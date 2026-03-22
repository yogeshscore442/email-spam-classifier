import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import string
import joblib

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

from wordcloud import WordCloud

def load_data(filepath='dataset/SMSSpamCollection'):
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath, sep='\t', header=None, names=['label', 'message'])
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    return df

def basic_eda(df, out_dir='visualizations'):
    print("Performing Basic EDA...")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    print(df.head())
    print("\nDataset Info:")
    df.info()
    print("\nClass Distribution:")
    print(df['label'].value_counts())
    
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='label', palette='viridis')
    plt.title('Class Distribution (0: Ham, 1: Spam)')
    plt.savefig(os.path.join(out_dir, 'class_distribution.png'))
    plt.close()

def preprocess_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in string.punctuation]
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(word) for word in tokens]
    return " ".join(tokens)

def plot_confusion_matrix(cm, model_name, out_dir='visualizations'):
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(os.path.join(out_dir, f'cm_{model_name}.png'))
    plt.close()

def generate_wordclouds(df, out_dir='visualizations'):
    print("Generating Word Clouds...")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
        
    spam_words = ' '.join(list(df[df['label'] == 1]['clean_message']))
    ham_words = ' '.join(list(df[df['label'] == 0]['clean_message']))
    
    spam_wc = WordCloud(width=600, height=400, min_font_size=10, background_color='white').generate(spam_words)
    plt.figure(figsize=(6,4), facecolor=None) 
    plt.imshow(spam_wc, interpolation='bilinear') 
    plt.axis("off") 
    plt.tight_layout(pad=0) 
    plt.savefig(os.path.join(out_dir, 'spam_wordcloud.png'))
    plt.close()

    ham_wc = WordCloud(width=600, height=400, min_font_size=10, background_color='white').generate(ham_words)
    plt.figure(figsize=(6,4), facecolor=None) 
    plt.imshow(ham_wc, interpolation='bilinear') 
    plt.axis("off") 
    plt.tight_layout(pad=0) 
    plt.savefig(os.path.join(out_dir, 'ham_wordcloud.png'))
    plt.close()

def train_and_evaluate(df):
    print("\nPreprocessing Text Data...")
    df['clean_message'] = df['message'].apply(preprocess_text)
    
    # Generate Word Clouds after text preprocessing
    generate_wordclouds(df)
    
    # Feature Extraction
    print("Extracting Features with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=6000, ngram_range=(1, 2))
    X = tfidf.fit_transform(df['clean_message']).toarray()
    y = df['label'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    from sklearn.ensemble import RandomForestClassifier
    models = {
        'NaiveBayes': MultinomialNB(alpha=0.1),
        'LogisticRegression': LogisticRegression(max_iter=1000, C=10),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, C=10, kernel='linear')
    }
    
    best_model = None
    best_f1 = 0
    best_model_name = ""
    
    print("\nTraining and Evaluating Models...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\n--- {name} ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        
        plot_confusion_matrix(cm, name)
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    print(f"\nBest Base Model: {best_model_name} with F1-Score: {best_f1:.4f}")
    
    print("\nOptimization: Basic Hyperparameter Tuning for Logistic Regression")
    param_grid = {'C': [0.1, 1, 10]}
    grid = GridSearchCV(LogisticRegression(max_iter=1000), param_grid, refit=True, verbose=2, cv=3)
    grid.fit(X_train, y_train)
    grid_pred = grid.predict(X_test)
    grid_f1 = f1_score(y_test, grid_pred)
    
    print("\nAfter GridSearchCV on Logistic Regression:")
    print(f"Accuracy:  {accuracy_score(y_test, grid_pred):.4f}")
    print(f"Precision: {precision_score(y_test, grid_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, grid_pred):.4f}")
    print(f"F1-Score:  {grid_f1:.4f}")
    
    if grid_f1 > best_f1:
        best_model = grid.best_estimator_
        best_model_name = "TunedLogisticRegression"
        best_f1 = grid_f1
    
    print("\nSaving Models...")
    joblib.dump(tfidf, 'vectorizer.pkl')
    joblib.dump(best_model, 'model.pkl')
    print(f"Saved 'vectorizer.pkl' and 'model.pkl' (Model: {best_model_name}).")

if __name__ == "__main__":
    df = load_data()
    basic_eda(df)
    train_and_evaluate(df)
