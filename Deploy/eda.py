import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import numpy as np

def run():
    st.title("Prediksi Harga Laptop")

    # #gambar 
    st.image("https://png.pngtree.com/thumb_back/fh260/background/20230526/pngtree-computer-store-with-many-computers-and-displays-image_2640586.jpg",
            caption="source: Google image")

    # header
    st.header("Latar Belakang")
    # markdown
    st.markdown('''
            Dalam era digital yang terus berkembang, kebutuhan masyarakat terhadap perangkat komputer portabel seperti laptop semakin meningkat. 
            Laptop kini tidak hanya digunakan untuk keperluan pekerjaan dan pendidikan, tetapi juga untuk hiburan, desain grafis, hingga gaming.
            Namun, beragamnya merek, spesifikasi, dan fitur laptop menyebabkan perbedaan harga yang cukup signifikan di pasaran.
            Hal ini sering kali membuat konsumen kesulitan dalam memperkirakan apakah harga suatu laptop sudah sesuai dengan spesifikasi yang ditawarkan. 
            '''  )

    st.header('Dataset')
    st.markdown(' Prediksi Harga Laptop')

    #load dataset
    data = pd.read_csv('laptop_price.csv', encoding='latin-1')
    
    # convert EURO ke IDR
    exchange_rate = 19500

    if 'Price' in data.columns:
        target_col = 'Price'
    elif 'Price_IDR' in data.columns:
        target_col = 'Price_IDR'
    elif 'Price_euros' in data.columns:
        target_col = 'Price_IDR'
        data['Price_IDR'] = data['Price_euros'] * exchange_rate
    else:
        raise ValueError("Tidak ditemukan kolom price yang jelas. Pastikan 'Price' atau 'Price_euros' ada.")
    
    # bikin dataframe baru khusus buat EDA
    df_eda = data.copy()
    # tampilkan dataframe
    st.dataframe(data)
    # Hapus teks "GB" dan ubah ke float atau int
    df_eda['Ram'] = df_eda['Ram'].str.replace('GB', '', regex=False).astype(float)
    # Hapus teks "GB" dan ubah ke float atau int
    df_eda['Weight'] = df_eda['Weight'].str.replace('kg', '', regex=False).astype(float)
    # ekstrasi angka GHz
    df_eda['Cpu_speed'] = df_eda['Cpu'].str.extract(r'(\d+\.\d+)').astype(float)

    #EDA
    st.header('Exploratory Data Analysis')

    st.subheader('Target Distribution')
    # rating histogram
    fig1 = plt.figure(figsize=(10,5))
    sns.histplot(df_eda[target_col].dropna(), kde=True)
    plt.title("Distribution of" + target_col)
    plt.xlabel("Price (IDR)")
    plt.tight_layout()
    plt.show()

     # menampilkan matplotlib chart
    st.pyplot(fig1)

    # Log-transform view (useful for heavy-tailed price)
    fig2 = plt.figure(figsize=(10,5))
    sns.histplot(np.log1p(df_eda[target_col].dropna()), kde=True)
    plt.title("Log(1 + Price)distribution")
    plt.tight_layout()
    plt.show()
     # menampilkan matplotlib chart
    st.pyplot(fig2)
     # insight
    st.markdown('Harga laptop secara alami memiliki distribusi tidak normal, dengan banyak produk murah dan sedikit produk premium. Transformasi log membantu menormalkan distribusi, mengurangi pengaruh outlier, dan meningkatkan performa model prediksi harga. Oleh karena itu, menggunakan nilai log(Price_IDR) sebagai target (y) saat training model adalah pilihan yang lebih baik dibandingkan harga asli.')

     # Eksplorasi Hubungan RAM dengan Harga
    st.subheader('Eksplorasi Hubungan RAM dengan Harga')
     #plotly chart
    fig3 = plt.figure(figsize=(8,4))
    sns.scatterplot(data=df_eda, x='Ram', y=target_col, alpha=0.6)
    sns.regplot(data=df_eda, x='Ram', y=target_col, scatter=False, color='red', ci=None)
    plt.title("Hubungan antara Kapasitas RAM dan Harga Laptop", fontsize=13, fontweight='bold')
    plt.xlabel("Kapasitas RAM (GB)")
    plt.ylabel("Harga (IDR)")
    plt.tight_layout()
    plt.show()
    st.plotly_chart(fig3)
    st.markdown('''Terlihat pola hubungan positif antara kapasitas RAM dan harga.
                semakin besar RAM, harga laptop cenderung meningkat signifikan.
                Hal ini masuk akal karena RAM merupakan komponen utama yang mempengaruhi performa.''')
    
    # Eksplorasi Hubungan Memory dengan Harga
    st.subheader('Eksplorasi Hubungan Memory dengan Harga')
    fig4 = plt.figure(figsize=(8,4))
    sns.scatterplot(data=df_eda, x='Inches', y=target_col, alpha=0.6)
    sns.regplot(data=df_eda, x='Inches', y=target_col, scatter=False, color='red', ci=None)
    plt.title("Hubungan antara Ukuran Layar dan Harga Laptop", fontsize=13, fontweight='bold')
    plt.xlabel("Ukuran Layar (Inch)")
    plt.ylabel("Harga (IDR)")
    plt.tight_layout()
    plt.show()
    st.plotly_chart(fig4)
    st.markdown('''- Hubungan antara ukuran layar dan harga terlihat cukup lemah.
                Laptop dengan layar besar tidak selalu lebih mahal, 
                spesifikasi internal lebih berpengaruh.''')
    
    # Eksplorasi Hubungan Berat Laptop dengan Harga
    st.subheader('Eksplorasi Hubungan Berat Laptop dengan Harga')
    fig5 = plt.figure(figsize=(8,4))
    sns.scatterplot(data=df_eda, x='Weight', y=target_col, alpha=0.6)
    sns.regplot(data=df_eda, x='Weight', y=target_col, scatter=False, color='red', ci=None)
    plt.title("Hubungan antara Berat Laptop dan Harga Laptop", fontsize=13, fontweight='bold')
    plt.xlabel("Berat (Kg)")
    plt.ylabel("Harga (IDR)")
    plt.tight_layout()
    plt.show()
    st.plotly_chart(fig5)
    st.markdown('''Berat laptop tidak menunjukan hubungan yang kuat terhadap harga.
                Laptop ringan tidak selalu lebih murah, 
                justru kadang lebih mahal karena menggunakan material premium. 
                ''')
    
    # Eksplorasi Hubungan Kecepatan CPU dengan Harga
    st.subheader('Eksplorasi Hubungan Kecepatan CPU dengan Harga')
    fig6 = plt.figure(figsize=(8,4))
    sns.scatterplot(data=df_eda, x='Cpu_speed', y=target_col, alpha=0.6)
    sns.regplot(data=df_eda, x='Cpu_speed', y=target_col, scatter=False, color='red', ci=None)
    plt.title("Hubungan antara Kecepatan Laptop dan Harga Laptop", fontsize=13, fontweight='bold')
    plt.xlabel("Kecepatan CPU (Ghz)")
    plt.ylabel("Harga (IDR)")
    plt.tight_layout()
    plt.show()
    st.plotly_chart(fig6)
    st.markdown('''Kecepatan CPU memperlihatkan hubungan positif dengan harga laptop.
                Laptop dengan prosesor berkecepatan tinggi umumnya memiliki harga premium karena performa lebih baik.
                ''')
    
    # Korelasi fitur numerik dengan harga
    num_cols = df_eda.select_dtypes(include=[np.number]).columns.tolist() 
    #drop target itu sendiri untuk ditampilkan
    num_cols_no_target = [c for c in num_cols if c != target_col] 

    if len(num_cols_no_target) > 0: 
        corr = df_eda[[target_col] + num_cols_no_target].corr() 
        st.subheader('Korelasi fitur numerik dengan harga')
        fig7 = plt.figure(figsize=(10,8)) 
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', center=0) 
        plt.title("Correlation matrix (including target)") 
        plt.tight_layout() 
        plt.show() 
        st.pyplot(fig7)
        st.markdown('''Berdasarkan analisis, RAM dan kecepatan CPU adalah faktor-faktor yang paling penting dan paling berkorelasi dengan harga laptop. 
                    Sementara itu, fitur seperti ukuran layar dan berat memiliki korelasi yang sangat lemah dengan harga. 
                    Korelasi antar fitur juga menunjukkan bahwa ukuran layar dan berat memiliki hubungan yang kuat, 
                    seperti yang diharapkan dalam dunia nyata.
                    ''')
        
     # Boxplot harga berdasarkan merek dan harga berdasarkan kategori lain jika ada
    cat_col = 'Company'
    target_col = 'Price_IDR'
    if cat_col:
        st.subheader('Boxplot harga berdasarkan merek dan harga berdasarkan kategori lain jika ada')
        fig8 = plt.figure(figsize=(12,6)) 
        # Pilih 8 brand teratas
        top = df_eda[cat_col].value_counts().nlargest(8).index 
        sns.boxplot(data=df_eda[df_eda[cat_col].isin(top)], x=cat_col, y=target_col) 
        plt.xticks(rotation=45) 
        plt.title("Price distribution per top brands") 
        plt.tight_layout() 
        plt.show()
        st.pyplot(fig8)
        st.markdown(''' Analisa :
                    - Acer adalah merek dengan harga yang paling terjangkau, dengan rentang harga yang sempit dan median yang rendah. 
                    - MSI adalah merek dengan harga premium, ditunjukkan dengan median harga tertinggi. 
                    - HP memiliki variasi produk yang paling luas dari segi harga, mulai dari yang terjangkau hingga yang sangat mahal. Ini juga ditunjukkan dengan adanya banyak produk pencilan dengan harga tinggi. 
                    - Merek-merek seperti Apple, Asus, Dell, Lenovo, dan Toshiba memiliki kisaran harga yang cukup kompetitif satu sama lain, dengan median yang serupa. 
                    - Secara umum, dari grafik ini terlihat bahwa Price_IDR atau harga dalam Rupiah memiliki distribusi yang berbeda-beda untuk setiap merek, yang menunjukkan perbedaan strategi harga dan target pasar.
                    ''')

    # viusalisasi based on user input
    st.subheader('Distribusi Data Fitur Laptop')

     # nama kolom yang ada Total-nya
    numeric_cols = ['Inches', 'Weight', 'Price_IDR']

     # user input
    pilihan = st.selectbox('Pilih atribut numerik untuk divisualisasikan:', 
                           options=numeric_cols)

     # visualisasi
    fig = plt.figure(figsize=(10, 5))
    sns.histplot(np.log1p(df_eda[pilihan].dropna()), kde=True, bins=30, color='skyblue')
    plt.title(f'Distribusi Log(1 + {pilihan})', fontsize=14)
    plt.xlabel(pilihan)
    plt.ylabel('Frekuensi')
    plt.tight_layout()
     # menampilkan visualisasi
    st.pyplot(fig)

if __name__ == '__main__':
    run()