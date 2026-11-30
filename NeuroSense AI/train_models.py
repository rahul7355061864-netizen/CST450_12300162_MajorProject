
import os
import joblib
import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    cross_val_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import mean_absolute_error, r2_score

# Load cleaned dataset
df = pd.read_csv("cleaned_student_data.csv")

os.makedirs("models", exist_ok=True)

def train_model(target, model, filename, excluded_columns):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    # Remove identifiers and columns that could leak the answer
    excluded = set(excluded_columns + [target, "Student_ID"])
    features = [c for c in df.columns if c not in excluded]

    X = df[features].copy()
    y = df[target].astype(str)

    # Detect column types
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Use stratification when every class has at least 2 records
    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42,
        stratify=stratify
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cross_validation_accuracy = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="accuracy",
    ).mean()

    print(f"\n{target} Test Accuracy: {accuracy * 100:.2f}%")
    print(
        f"{target} 5-Fold Accuracy: "
        f"{cross_validation_accuracy * 100:.2f}%"
    )
    print(classification_report(y_test, predictions, zero_division=0))

    # Save model and the information needed by Streamlit
    bundle = {
        "pipeline": pipeline,
        "features": features,
        "sample": X.iloc[0].to_dict(),
        "accuracy": cross_validation_accuracy,
        "target": target
    }

    joblib.dump(bundle, f"models/{filename}")
    print(f"Saved: models/{filename}")


# Train Stress Level model
train_model(
    target="Stress_Level",
    model=LogisticRegression(
        C=2.0,
        max_iter=3000,
        class_weight="balanced",
    ),
    filename="stress_level_model.pkl",
    excluded_columns=["Sleep_Quality", "Mental_Wellness",
                      "Current_Percentage"]
)

# Train Sleep Quality model
train_model(
    target="Sleep_Quality",
    model=RandomForestClassifier(
        n_estimators=500,
        random_state=42,
        class_weight="balanced",
        max_depth=10,
        max_features=0.7,
        min_samples_leaf=1,
    ),
    filename="sleep_quality_model.pkl",
    excluded_columns=["Stress_Level", "Mental_Wellness",
                      "Current_Percentage"]
)


# Train Academic Score model
academic_excluded = [
    "Stress_Level",
    "Sleep_Quality",
    "Mental_Wellness",
    "Current_Percentage",
]
academic_features = [
    column for column in df.columns
    if column not in academic_excluded + ["Student_ID"]
]
academic_X = df[academic_features].copy()
academic_y = df["Current_Percentage"].astype(float)

academic_numeric_cols = academic_X.select_dtypes(include="number").columns.tolist()
academic_categorical_cols = academic_X.select_dtypes(exclude="number").columns.tolist()

academic_numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
academic_categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
academic_preprocessor = ColumnTransformer([
    ("numeric", academic_numeric_pipe, academic_numeric_cols),
    ("categorical", academic_categorical_pipe, academic_categorical_cols)
])
academic_pipeline = Pipeline([
    ("preprocessor", academic_preprocessor),
    ("regressor", LinearRegression())
])

academic_X_train, academic_X_test, academic_y_train, academic_y_test = train_test_split(
    academic_X,
    academic_y,
    test_size=0.20,
    random_state=42
)
academic_pipeline.fit(academic_X_train, academic_y_train)
academic_predictions = academic_pipeline.predict(academic_X_test)
academic_cv = KFold(n_splits=5, shuffle=True, random_state=42)
academic_r2 = cross_val_score(
    academic_pipeline,
    academic_X,
    academic_y,
    cv=academic_cv,
    scoring="r2",
).mean()
academic_mae = -cross_val_score(
    academic_pipeline,
    academic_X,
    academic_y,
    cv=academic_cv,
    scoring="neg_mean_absolute_error",
).mean()

academic_bundle = {
    "pipeline": academic_pipeline,
    "features": academic_features,
    "sample": academic_X.iloc[0].to_dict(),
    "accuracy": academic_r2,
    "mae": academic_mae,
    "target": "Current_Percentage"
}

joblib.dump(academic_bundle, "models/academic_score_model.pkl")
print(
    "\nAcademic Score Model "
    f"Test R2: {r2_score(academic_y_test, academic_predictions):.4f}, "
    f"Test MAE: {mean_absolute_error(academic_y_test, academic_predictions):.2f}"
)
print(
    "Academic Score Model "
    f"5-Fold R2: {academic_r2:.4f}, "
    f"5-Fold MAE: {academic_mae:.2f}"
)
print("Saved: models/academic_score_model.pkl")