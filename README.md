# 🏠 House Price Predictor  

This project implements a **machine learning model for predicting house prices** using regression techniques.  
It is trained on housing datasets and supports custom input for generating predictions.  

---

## 🔑 Key Highlights  
- End-to-end pipeline: data preprocessing → model training → evaluation → predictions  
- Handles missing values, feature scaling, and encoding  
- Exports predictions directly to `output.csv`    
- Modular code for easy experimentation with different algorithms  

---

## 📂 Project Structure  
house_price_predictor/
│── main.py # Main script to run predictions
│── housing.csv # Training dataset
│── input.csv # Input file for predictions
│── output.csv # Predicted house prices
│── requirements.txt # Python dependencies
│── models/
│ └── README.md # Instructions about models (pickles excluded from repo)
│── README.md
│── .gitignore

---

## ⚙️ Installation  
1. Clone the repository  
```bash
git clone https://github.com/akshmhr/house_price_predictor.git
cd house_price_predictor
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📦 Models
The trained model (model.pkl) and preprocessing pipeline (pipeline.pkl) are not included in this repository because of GitHub’s file size limits.
👉 You can:
Train your own model using main.py and housing.csv

Example usage after placing models:

```python
import joblib

# Load pipeline and model
pipeline = joblib.load("models/pipeline.pkl")
model = joblib.load("models/model.pkl")
```

---

## 🚀 Usage
1. Prepare your input data in input.csv.
2. Run the model:
```bash
python main.py
```
3. Predictions will be saved in output.csv.
4. You can retrain the model using housing.csv or your own dataset.

---

## 🤝 Contributing
Pull requests are welcome! For major changes, please open an issue first to discuss what you’d like to change.

---

## 📜 License
This project is licensed under the MIT License.
