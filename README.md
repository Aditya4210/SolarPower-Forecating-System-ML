# SolarPower-Forecating-System-ML
Built a machine learning model to forecast solar power generation using historical photovoltaic plant data. Applied feature engineering and compared multiple regression algorithms, achieving an R² score of approximately 0.89 using Random Forest Regression. Developed a Flask web application for real-time power prediction.

# ☀️ Solar Power Generation Forecasting System

## 📌 Project Overview

The Solar Power Generation Forecasting System is a Machine Learning-based application that predicts solar power generation using historical solar plant data. The project helps estimate future power output, enabling better energy management and planning for solar power plants.

The system analyzes various factors such as AC Power, DC Power, Daily Yield, and Total Yield to generate accurate predictions using regression algorithms.

---

## 🚀 Features

- Data Cleaning and Preprocessing
- Feature Engineering from Time-Series Data
- Exploratory Data Analysis (EDA)
- Multiple Machine Learning Models Comparison
- Solar Power Output Prediction
- Performance Evaluation using Regression Metrics
- User-Friendly Web Interface using Flask
- Real-Time Prediction Capability

---

## 🛠️ Technologies Used

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Joblib

### Web Framework
- Flask

### Development Tools
- Jupyter Notebook
- VS Code

### Version Control
- Git
- GitHub

---

## 📊 Machine Learning Models Used

1. Decision Tree Regressor
2. K-Nearest Neighbors (KNN)
3. Random Forest Regressor

After comparing the performance of all models, Random Forest Regressor provided the best prediction accuracy.

---

## 📈 Model Evaluation

Evaluation Metrics Used:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Results

| Model | Performance |
|---------|------------|
| Decision Tree | Good |
| KNN Regressor | Better |
| Random Forest Regressor | Best |

Achieved approximately **86%–89% prediction accuracy (R² Score)** using Random Forest Regression.

---

## 📂 Project Structure

```text
Solar-Power-Forecasting-System/
│
├── dataset/
├── notebooks/
├── static/
├── templates/
├── app.py
├── model.pkl
├── requirements.txt
├── README.md
└── screenshots/
```

---

## ⚙️ Installation & Setup

### Clone Repository

```bash
git clone https://github.com/Aditya4210/SolarPower-Forecating-System-ML.git
```

### Navigate to Project Folder

```bash
cd SolarPower-Forecating-System-ML
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python app.py
```

Open your browser and visit:

```text
http://localhost:5000
```

---

## 📷 Screenshots

### Home Page
(Add Screenshot Here)

### Prediction Page
(Add Screenshot Here)

### Model Performance Graph
(Add Screenshot Here)

---

## 💡 Future Enhancements

- Weather API Integration
- Deep Learning Models (LSTM)
- Live Solar Plant Monitoring Dashboard
- Cloud Deployment
- Mobile Application Support

---

## 🎯 Learning Outcomes

Through this project, I gained hands-on experience in:

- Data Preprocessing
- Feature Engineering
- Machine Learning Model Development
- Regression Analysis
- Flask Web Development
- Git & GitHub Version Control

---

## 👨‍💻 Author

**Aditya Kumar Pal**

M.Tech Computer Science & Engineering

GitHub: https://github.com/Aditya4210

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.
