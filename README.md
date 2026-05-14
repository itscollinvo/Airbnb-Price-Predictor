# Airbnb Price Predictor

A machine learning project focused on predicting Airbnb listing prices in New York City using data analysis, feature engineering, and regression models built with Python.

## Overview

This project explores the Airbnb NYC 2019 dataset to analyze factors that influence listing prices and develop predictive models capable of estimating Airbnb prices based on listing characteristics.

The project includes:
- Data cleaning and preprocessing
- Exploratory data analysis (EDA)
- Feature engineering
- Machine learning model development
- Backend API integration with FastAPI

## Tech Stack

### Languages
- Python

### Libraries & Frameworks
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- FastAPI

### Tools
- Jupyter Notebook
- Git & GitHub

---

# Project Structure

```bash
Airbnb-Price-Predictor/
│
├── backend/
│   ├── app.py                  # FastAPI backend
│   ├── data/
│   │   └── AB_NYC_2019.csv    # Dataset
│   └── model/
│       └── explore.ipynb       # Data analysis + model experimentation
│
└── README.md
```

Features
- Cleans and processes Airbnb NYC listing data
- Performs exploratory data analysis on:
= Price distribution
- Neighborhood trends
- Room type impacts
- Availability patterns
- Builds machine learning regression models
- Serves predictions through a FastAPI backend
