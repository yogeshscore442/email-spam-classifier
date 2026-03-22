# Spam Zero: Premium Email & SMS Classifier

This is a complete end-to-end Machine Learning project to classify emails and SMS messages as **Spam** or **Ham** (Not Spam). The project features a premium modern UI built with Streamlit, advanced Natural Language Processing (NLP) techniques, and machine learning models for high accuracy.

## Features
- **Premium User Interface:** A visually appealing web application packed with 3D effects, gradient styles, and animations.
- **NLP Preprocessing:** Advanced text cleaning including tokenization, stopword removal, and stemming using `nltk`.
- **Machine Learning Classifiers:** Trained using models like Logistic Regression / Naive Bayes via `scikit-learn` and TF-IDF vectorization.
- **Interactive Visualizations:** View class distributions, confusion matrices, and frequent keywords (WordClouds) directly from the dashboard.
- **Real-Time Prediction:** Classify any input message instantly.

## Project Structure
- `download_data.py`: Script to download or setup the dataset.
- `train_model.py`: Script to preprocess data, train the NLP model, generate visualizations, and save the model as `.pkl` files.
- `app.py`: The main Streamlit web application script.
- `requirements.txt`: Python package dependencies required to run the project.
- `vectorizer.pkl` / `model.pkl`: Saved pre-trained TF-IDF vectorizer and Machine Learning model.
- `visualizations/`: Folder containing graphs and word clouds generated during training.
- `sample_messages.txt`: Example spam/ham messages for testing.

## How to Run the Project Locally

Follow these steps to set up and run the application on your machine:

### 1. Create a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

### 2. Install Dependencies
Make sure you are in the project folder and run:
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
```bash
python download_data.py
```

### 4. Train the Model
This step will train the Machine Learning model, save `model.pkl` & `vectorizer.pkl`, and generate visualizations:
```bash
python train_model.py
```

### 5. Run the Streamlit Web Application
```bash
streamlit run app.py
```
This will open your default web browser to the application (usually `http://localhost:8501`).

---

## How to Upload to GitHub

To upload this project to your GitHub repository, run the following commands in your terminal:

1. **Initialize Git:**
   ```bash
   git init
   ```
2. **Add Files:**
   ```bash
   git add .
   ```
3. **Commit Your Code:**
   ```bash
   git commit -m "Initial commit: Email Spam Classifier Project"
   ```
4. **Link to GitHub (Replace `<your-repo-link>` with your actual GitHub repository URL):**
   ```bash
   git remote add origin <your-repo-link>
   ```
5. **Push the Code:**
   ```bash
   git branch -M main
   git push -u origin main
   ```

> **Note:** Consider creating a `.gitignore` file to ignore large folders or generic files like `venv/`, `__pycache__/`, or the raw dataset before uploading to GitHub.
