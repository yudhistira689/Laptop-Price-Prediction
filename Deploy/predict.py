import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json


# Load all files
with open('best_model_gradient_boosting.pkl', 'rb') as file:
    best_model = pickle.load(file)


def run():
    # judul
    st.title('Prediction Harga Laptop')
    st.write('Isi spesifikasi laptop di bawah ini untuk memperkirakan harganya.')
    # user input
    with st.form(key='laptop_form'):
        # Input fitur sesuai dataset
        company = st.selectbox('Pilih Perusahaan', 
                               ['Dell', 'HP', 'Lenovo', 'Asus', 'Acer', 'Apple', 'MSI', 'Toshiba', 'Samsung'])
        
        product = st.text_input('Nama Produk', placeholder='Contoh: Inspiron 15 7000')
        
        typename = st.selectbox('Tipe Laptop', 
                                ['Notebook', 'Gaming', 'Ultrabook', '2 in 1 Convertible', 'Workstation', 'Netbook'])
        
        inches = st.number_input('Ukuran Layar (Inch)', min_value=10.0, max_value=18.0, value=15.6, step=0.1)
        
        screenres = st.text_input('Resolusi Layar', placeholder='Contoh: 1920x1080')
        
        cpu = st.text_input('Prosesor', placeholder='Contoh: Intel Core i5 7200U 2.5GHz')
        
        ram = st.selectbox('RAM', ['4GB', '8GB', '16GB', '32GB'])
        
        memory = st.text_input('Storage', placeholder='Contoh: 256GB SSD / 1TB HDD')
        
        gpu = st.text_input('GPU', placeholder='Contoh: Nvidia GeForce GTX 1050')
        
        opsys = st.selectbox('Sistem Operasi', ['Windows 10', 'Mac OS X', 'Linux', 'No OS'])
        
        weight = st.text_input('Berat Laptop', placeholder='Contoh: 2.5kg')

        # subnmit button
        submit = st.form_submit_button('Prediksi Harga')


    if submit:    

    # Create a new data
    # Use all columns not just the results of feature selection

        data_inf = pd.DataFrame([{
            'Company': company,
            'Product': product,
            'TypeName': typename,
            'Inches': inches,
            'ScreenResolution': screenres,
            'Cpu': cpu,
            'Ram': ram,
            'Memory': memory,
            'Gpu': gpu,
            'OpSys': opsys,
            'Weight': weight
        }])

        st.write('### Data yang Anda Masukkan:')
        st.dataframe(data_inf)


        # Predict using Linear Regression
        prediksi_harga = best_model.predict(data_inf)
        # Gabungkan hasil prediksi ke dataframe
        data_inf['Predicted Price'] = prediksi_harga

        st.success(f"**Perkiraan Harga Laptop:** Rp {int(prediksi_harga)}")

if __name__ == '__main__':
    run()