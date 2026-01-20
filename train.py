import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib


DATA_FILE : str = 'data.csv'


def create_pipeline_model() -> Pipeline:
    """
    Create and return a scikit-learn Pipeline for loan approval prediction.

    The pipeline standardizes features using StandardScaler and then applies
    an RBF-kernel Support Vector Machine classifier.

    Returns
    -------
    Pipeline
        A configured but untrained scikit-learn Pipeline.
    """
    return Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=1.0, gamma="scale"))])


def read_data() -> tuple[np.ndarray, pd.Series]:
    """
    Load the dataset from CSV, clean it, and extract features and labels.

    Processing steps:
    - Read CSV into a DataFrame
    - Drop rows with missing values
    - Convert 'Married' from Yes/No to 1/0
    - Build the feature matrix X
    - Extract the target vector y

    Returns
    -------
    tuple (X, y)
        X : np.ndarray
            Feature matrix of shape (n_samples, n_features).
        y : pd.Series
            Target labels (Loan_Status).
    """
    df = pd.read_csv(DATA_FILE)
    df = df.dropna()
    df["Married"] = (df["Married"] == "Yes").astype(int)
    x = np.column_stack([df['ApplicantIncome'], df['CoapplicantIncome'], df['LoanAmount'], df['Loan_Amount_Term'], df['Credit_History'], df['Married']])
    y = df['Loan_Status']
    return x, y


def train_model(model : Pipeline, x : np.ndarray, y : pd.Series) -> None:
    """
    Train the provided machine learning model.

    Parameters
    ----------
    model : Pipeline
        A scikit-learn Pipeline containing preprocessing and an estimator.
    X : np.ndarray
        Feature matrix.
    y : pd.Series
        Target labels.
    """
    model.fit(x, y)


def save_model(model : Pipeline, model_name : str) -> None:
    """
    Serialize and save the trained model to disk using joblib.

    Parameters
    ----------
    model : Pipeline
        A trained scikit-learn model pipeline.
    model_name : str
        Base name of the output file (without extension).
    """
    joblib.dump(model, f'{model_name}.joblib')


def main() -> None:
    model_loan = create_pipeline_model()
    x, y = read_data()
    train_model(model_loan, x, y)
    save_model(model_loan, 'loan')


if __name__ == '__main__':
    main()