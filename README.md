# 🏠 House Price Predictor  

This project implements a **machine learning model for predicting house prices** using regression techniques.  
It is trained on housing datasets and supports custom input for generating predictions.  

---

## 🔑 Key Highlights  
- End-to-end pipeline: data preprocessing → model training → evaluation → predictions  
- Handles missing values, feature scaling, and encoding  
- Exports predictions directly to `output.csv`  
- Includes visualization of model predictions (`results/sample_prediction.png`)  
- Modular code for easy experimentation with different algorithms  

---

## 📂 Project Structure  
house_price_predictor/
│── main.py # Main script to run predictions
│── housing.csv # Training dataset
│── input.csv # Input file for predictions
│── output.csv # Predicted house prices
│── requirements.txt # Python dependencies
│── results/
│ └── sample_prediction.png # Example prediction visualization
│── models/
│ └── model.pkl
│ └── pipeline.pkl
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
Pre-trained model and pipeline pickle files are included in the `models/` directory.  
- `model.pkl` → Trained regression model  
- `pipeline.pkl` → Preprocessing pipeline (scaling, encoding, etc.)  

You can directly use them without retraining:  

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