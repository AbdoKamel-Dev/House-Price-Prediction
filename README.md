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
pip install streamlit pandas scikit-learn
streamlit run Stremlit_price.py
```

The app needs only `train.csv`, which is in this repo. On the first run it rebuilds everything from that file: the cleaning steps, the 80/20 split, the four models, the comparison metrics and the best model. It takes a few seconds and is cached for the rest of the session, so no model files have to be committed.
