CARA DEPLOY STREAMLIT
1. Upload app.py, requirements.txt, dan model_tangisan_bayi.joblib ke SATU folder/repository GitHub.
2. Di Streamlit Community Cloud, pilih repository tersebut dan set Main file path menjadi app.py.
3. Pastikan versi Python yang dipilih kompatibel dengan semua dependency (disarankan Python 3.11).
4. Deploy. Jika baru pertama kali deploy, tunggu proses instalasi dependency selesai.
5. Untuk prediksi, unggah file audio WAV dengan durasi minimal 0,5 detik.

Catatan:
- Nama model sudah diseragamkan menjadi model_tangisan_bayi.joblib.
- Versi scikit-learn dipertahankan 1.6.1 karena model joblib dilatih dengan versi tersebut.
- Hasil prediksi adalah demonstrasi model, bukan diagnosis medis.
