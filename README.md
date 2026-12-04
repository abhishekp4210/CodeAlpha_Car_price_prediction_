# 🚗 Car Price Prediction Using Machine Learning

## 🔗 Live Demo
**Try the project here:** https://http-car-price.streamlit.app/

## 📌 Project Overview
Car Price Prediction is a Machine Learning project that predicts the estimated resale price of a used car based on various features such as manufacturing year, present price, kilometers driven, fuel type, seller type, transmission, and previous owners.

The project uses Machine Learning algorithms to analyze car-related data and estimate the selling price. A simple and interactive web application is developed using Streamlit to allow users to enter car details and get instant predictions.

## 🎯 Project Objectives
- Analyze used car dataset.
- Perform data cleaning and preprocessing.
- Explore relationships between different car features and selling prices.
- Train and evaluate Machine Learning regression models.
- Select the best-performing model.
- Build an interactive web application for price prediction.

## 🛠️ Technologies & Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning and model evaluation |
| Joblib | Saving and loading the trained model |
| Streamlit | Building the web application |
| VS Code | Development environment |
| GitHub | Project hosting and version control |

## 📊 Dataset
The project uses a used car dataset containing information about:
- Car Name
- Manufacturing Year
- Selling Price
- Present Price
- Kilometers Driven
- Fuel Type
- Seller Type
- Transmission
- Previous Owners

The target variable is **Selling Price**.

## ⚙️ Project Workflow

1. **Data Collection:** Loaded the used car dataset using Pandas.
2. **Data Cleaning:** Checked missing values and removed duplicate records.
3. **Exploratory Data Analysis (EDA):** Used graphs and a correlation heatmap to understand the dataset.
4. **Data Preprocessing:** Created a Car Age feature, removed unnecessary columns, and converted categorical variables using One-Hot Encoding.
5. **Model Training:** Trained Linear Regression and Random Forest Regression models.
6. **Model Evaluation:** Compared models using R² Score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).
7. **Model Selection:** Selected the best-performing model based on evaluation results.
8. **Model Saving:** Saved the trained model using Joblib.
9. **Web Application:** Developed an interactive prediction interface using Streamlit.
10. **Deployment:** Deployed the application using Streamlit Community Cloud.

## 🤖 Machine Learning Models
- Linear Regression
- Random Forest Regression

The models were evaluated using regression performance metrics, and the better-performing model was selected for prediction.

## 🌐 Web Application
The Streamlit web application allows users to:
- Enter car details.
- Select fuel type, seller type, and transmission.
- Enter manufacturing year and kilometers driven.
- Predict the estimated resale price.
- View the predicted price in lakhs.

## 🚀 How to Run Locally

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Car-Price-Prediction.git
```

Navigate to the project folder:

```bash
cd Car-Price-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Car-Price-Prediction/
│
├── app.py
├── main.py
├── predict.py
├── best_car_price_model.pkl
├── requirements.txt
├── README.md
└── dataset/
    └── car data.csv
```

## 🔮 Future Improvements
- Improve prediction accuracy with additional data.
- Add more Machine Learning algorithms.
- Improve the user interface and dashboard.
- Add more car details and advanced filtering options.



---

⭐ If you find this project useful, consider giving the repository a star!
