# Judul Project
Prediksi Harga Laptop
## Repository Outline
```
1. README.md                            - Penjelasan gambaran umum project
2. P1M2_yudhistira.ipynb                - Notebook utama berisi proses EDA, preprocessing, modeling, dan evaluasi
3. P1M2_yudhistira_conceptual.txt       - jawaban dari soal di readme
4. P1M2_yudhistira_inf.ipynb            - Model inference.
5. laptop_price.csv                     - Dataset yang digunakan dalam proyek.
6. best_model_gradient_boosting.pkl     - Model machine learning terbaik yang telah disimpan
7. eda.py                               - isi dari grafik eda yang kitabuat
8. predict.py                           - form data set untuk kita predict nanti
9. requirements.txt                     - libraries yang kita pakai
10. streamlit_app.py
```

## Problem Background
Perkembangan teknologi yang pesat membuat laptop menjadi perangkat penting untuk bekerja, belajar, hingga hiburan. Namun, beragamnya merek dan spesifikasi membuat harga laptop di pasaran sangat bervariasi. Konsumen sering kali kesulitan memperkirakan apakah harga yang ditawarkan sudah sesuai dengan spesifikasi yang diberikan. 

Untuk mengatasi hal tersebut, proyek ini bertujuan membangun model machine learning yang mampu memprediksi harga laptop berdasarkan spesifikasinya. Dengan adanya model ini, diharapkan dapat membantu calon pembeli dan produsen dalam memperkirakan harga pasar yang sesuai. 

## Project Output
Output dari proyek ini adalah: 

- Model regresi machine learning terbaik (Gradient Boosting Regressor) untuk memprediksi harga laptop. 

- Aplikasi web interaktif berbasis Streamlit yang memungkinkan pengguna memasukkan spesifikasi laptop dan mendapatkan estimasi harga dalam Rupiah. 

## Data
Dataset yang digunakan: laptop_price.csv 

Deskripsi singkat: 
- Jumlah baris: 1.303 data laptop 
- Jumlah kolom: 13 kolom fitur 

- Fitur-fitur utama:  
    - Company, Product, TypeName, Inches, ScreenResolution, Cpu, Ram, Memory, Gpu, OpSys, Weight, Price_euros 

- Target kolom: Price_euros 
- Beberapa kolom memiliki missing values dan tipe data campuran (numerik & kategorikal) 
- Data dibersihkan dan diolah melalui tahap feature engineering sebelum modeling. 

## Method
Proyek ini menggunakan pendekatan Supervised Learning (Regresi) dengan beberapa model pembanding: 
- K-Nearest Neighbors (KNN) 
- Support Vector Machine (SVM) 
- Decision Tree 
- Random Forest 
- Gradient Boosting 

Tahapan utama: 

1. Data Loading & Cleaning 
2. Feature Engineering (handling missing values, outliers, encoding, scaling) 
3. Model Training & Cross Validation 
4. Hyperparameter Tuning 
5. Model Evaluation (MAE, RMSE) 
6. Model Saving dengan Pickle 
7. Deployment via Streamlit 

Model terbaik berdasarkan evaluasi adalah Gradient Boosting Regressor, menunjukkan model mampu menjelaskan sekitar 76% variasi harga laptop. 

## Stacks
Bahasa Pemrograman & Tools 
- Python 3.9 
- Jupyter Notebook 
- Streamlit 

Library Python Utama 
- pandas, numpy, matplotlib, seaborn 
- scikit-learn (machine learning & preprocessing) 
- pickle (model serialization) 

## Reference
- Dataset sumber: laptop_price.csv (Kaggle(https://www.kaggle.com/datasets/muhammetvarl/laptop-price/code)) 
- Deployment: ((Streamlit Cloud / local Streamlit app)https://deploymilstone2.streamlit.app/) 