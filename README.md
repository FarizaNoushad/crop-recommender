# 🌱 Crop Recommendation System

This project is a **Machine Learning-based Crop Recommendation System** that suggests the best crop for farmers based on soil nutrients and weather conditions.

## 📌 Overview
- Input: Soil nutrients (N, P, K), Temperature, Humidity, pH, and Rainfall.
- Output: Recommended crop (e.g., Rice, Wheat, Maize, etc.).
- The system uses a **Random Forest Classifier** trained on a standard crop dataset.

## ⚙️ Tech Stack
- **Language**: Python  
- **Libraries**: Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn, Streamlit  
- **Model**: Random Forest Classifier  
- **Frontend**: Streamlit web app  

## 📊 Dataset
The dataset contains soil & climate conditions with crop labels.  
Columns include:  
- Nitrogen (N)  
- Phosphorus (P)  
- Potassium (K)  
- Temperature  
- Humidity  
- pH value  
- Rainfall  
- Crop label  

## 🚀 How to Run
1. Clone the repo:
   ```bash
   git clone https://github.com/FarizaNoushad/crop-recommender.git
   cd crop-recommender

2. Install dependencies:
   ```bash
   pip install -r requirements.txt

streamlit run app.py

