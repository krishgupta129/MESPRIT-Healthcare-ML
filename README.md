# MESPRIT-Healthcare-ML (MESPRIT:- Medical Evaluation System for Patient Risks, Insight & Triage)
AI-powered healthcare decision support system with 5 ML models for disease prediction, readmission risk, cost estimation, mortality scoring, and KTAS triage
Overview
MESPRIT is a Flask-based web application that integrates multiple machine learning models to assist healthcare professionals in making informed clinical decisions. The system includes user authentication, prediction history tracking, and five specialized predictive modules.

System Features
i)User Authentication: Secure signup/login with password hashing​
ii)Prediction History: Tracks all predictions per user with timestamps​
iii)Real-time Predictions: Instant results via RESTful API endpoints​
iv)Responsive UI: Clean, intuitive interface for clinical use​
v)SQLite Database: Lightweight data persistence for users and predictions

Tech Stack
Backend
Flask: Web framework with CORS support​
Python 3.x: Core programming language​
SQLite: Database for user management and history​
Scikit-learn: ML model training and inference​
Pandas/NumPy: Data processing​

Frontend
HTML5/CSS3: Responsive UI design​
JavaScript: Dynamic form handling and API calls​
Bootstrap (implied): UI components

Machine Learning
XGBoost/Random Forest: Ensemble classifiers​
Label Encoding: Categorical feature handling​
StandardScaler: Feature normalization for KTAS model​
Pickle: Model serialization

Project Structure
mesprit/
├── app.py                         
├── MESPRITv2_MRC.ipynb            
├── models/
│   ├── MDPv2.pkl                 
│   ├── readmission_risk_model.pkl
│   ├── cost_estimation_model.pkl  
│   └── ktas_model.pkl           
├── templates/
│   ├── login.html               
│   ├── signup.html               
│   ├── dashboard.html             
│   ├── disease.html             
│   ├── readmission.html          
│   ├── cost.html                 
│   ├── mortality.html           
│   └── ktas.html               
├── static/                    
├── users.db                   
└── requirements.txt               


Disclaimer
⚠️ Important: This system is designed as a clinical decision support tool and should NOT replace professional medical judgment. All predictions should be reviewed by qualified healthcare professionals before making clinical decisions.
