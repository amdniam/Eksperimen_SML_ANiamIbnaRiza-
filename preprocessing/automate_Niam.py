
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_telco_data(
    input_path="WA_Fn-UseC_-Telco-Customer-Churn.csv",
    output_dir="telco_preprocessing"
):
    """
    Fungsi untuk melakukan preprocessing otomatis pada dataset Telco Customer Churn.
    Output:
    - telco_customer_churn_preprocessed.csv
    - train.csv
    - test.csv
    """

    # Membaca dataset
    df = pd.read_csv(input_path)

    # Membuat salinan data
    df_clean = df.copy()

    # Menghapus kolom identifier
    if "customerID" in df_clean.columns:
        df_clean = df_clean.drop(columns=["customerID"])

    # Mengubah TotalCharges menjadi numerik
    df_clean["TotalCharges"] = pd.to_numeric(
        df_clean["TotalCharges"],
        errors="coerce"
    )

    # Mengisi missing value pada TotalCharges
    df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(
        df_clean["TotalCharges"].median()
    )

    # Encoding target
    df_clean["Churn"] = df_clean["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Menentukan fitur numerik dan kategorikal
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    categorical_features = [
        col for col in df_clean.columns
        if col not in numeric_features + ["Churn"]
    ]

    # One-hot encoding
    df_encoded = pd.get_dummies(
        df_clean,
        columns=categorical_features,
        drop_first=True
    )

    # Scaling fitur numerik
    scaler = StandardScaler()
    df_encoded[numeric_features] = scaler.fit_transform(
        df_encoded[numeric_features]
    )

    # Memisahkan fitur dan target
    X = df_encoded.drop(columns=["Churn"])
    y = df_encoded["Churn"]

    # Split train-test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Menggabungkan fitur dan target
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)

    # Membuat folder output
    os.makedirs(output_dir, exist_ok=True)

    # Menyimpan hasil preprocessing
    df_encoded.to_csv(
        os.path.join(output_dir, "telco_customer_churn_preprocessed.csv"),
        index=False
    )

    train_data.to_csv(
        os.path.join(output_dir, "train.csv"),
        index=False
    )

    test_data.to_csv(
        os.path.join(output_dir, "test.csv"),
        index=False
    )

    print("Preprocessing selesai.")
    print(f"Dataset hasil preprocessing disimpan di folder: {output_dir}")
    print(f"Shape data penuh: {df_encoded.shape}")
    print(f"Shape train data: {train_data.shape}")
    print(f"Shape test data: {test_data.shape}")

    return df_encoded, train_data, test_data


if __name__ == "__main__":
    preprocess_telco_data()
