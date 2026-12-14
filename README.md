# Prototipe Sales Intelligence PT X

## Fitur
- Ringkasan transaksi
- Customer Intelligence: RFM
- Product Intelligence: ABC
- Demand Forecasting: Naive, Moving Average, SES
- Rekomendasi taktis berbasis aturan
- Pemeriksaan kualitas data

## Menjalankan aplikasi
1. Install Python 3.10 atau lebih baru.
2. Buka terminal pada folder ini.
3. Jalankan:
   ```bash
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Pada sidebar aplikasi, unggah workbook `Prototipe_Sales_Intelligence_PT_X_Tahap3_Analisis_Kategori.xlsx`.

## Catatan metodologis
- Data perlu divalidasi, khususnya kategori dan satuan produk.
- Forecasting bersifat eksploratif karena periode historis terbatas dan permintaan sporadis.
- Hasil forecasting tidak sama dengan kuantitas pembelian optimal. Perhitungan kebutuhan bersih memerlukan data stok, PO berjalan, lead time, dan safety stock.
- RFM memakai invoice unik sebagai Frequency.
- ABC menggunakan nilai penjualan pada kolom `Total`.
