# House-Price-Prediction

Estimates a house price from property features (overall quality, living area, year built, rooms, basement, garage, bathrooms, fireplaces), with a regression model served through a small Streamlit app.

## What is here

- `task.ipynb` - the notebook: exploring the data, preparing the features and training the regression models.
- `Stremlit_price.py` - the Streamlit app. It shows the best model's R2, MAE and RMSE, takes the house details, and prints an estimated price. The file name keeps its original spelling.
- `train.csv` - the training data.

## Tools

Python, pandas, scikit-learn, joblib, Streamlit.

## Running the app

```bash
pip install streamlit pandas scikit-learn joblib
streamlit run Stremlit_price.py
```

The app loads three files from its own folder: `house_price_model.pkl`, `model_columns.pkl` and `model_results.csv`. None of them are committed in this repo, so the app will stop at startup until they are added.
