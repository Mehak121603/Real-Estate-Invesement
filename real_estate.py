import pandas as pd
import numpy as np
import os

from rich.jupyter import display
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
import joblib

# Optional: MLflow (if installed)
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except Exception:
    MLFLOW_AVAILABLE = False
    print("MLflow not available — continuing without MLflow logging.")

DATA_PATH = "/mnt/data/india_housing_prices.csv"  # change if different
df = pd.read_csv(DATA_PATH)
print("Loaded:", df.shape)

# quick peek
display(df.head())



def preprocess_basic(df):
    df = df.copy()
    # unify column names (strip)
    df.columns = [c.strip() for c in df.columns]

    # Ensure numeric fields
    # Price_in_Lakhs may contain commas or currency markers, make numeric
    if 'Price_in_Lakhs' in df.columns:
        df['Price_in_Lakhs'] = (
            df['Price_in_Lakhs'].astype(str)
            .str.replace(',', '')
            .str.replace('₹', '')
            .str.strip()
            .replace('', np.nan)
        ).astype(float)

    # Size_in_SqFt to numeric (sometimes "1200 sqft" strings)
    if 'Size_in_SqFt' in df.columns:
        df['Size_in_SqFt'] = (
            df['Size_in_SqFt'].astype(str)
            .str.extract(r'(\d+\.?\d*)')[0]
            .astype(float)
        )

    # Price_per_SqFt if missing, compute it
    if 'Price_per_SqFt' not in df.columns or df['Price_per_SqFt'].isna().sum() > 0:
        df['Price_per_SqFt'] = df['Price_in_Lakhs'] * 100000 / df['Size_in_SqFt']  # convert lakhs->INR

    # Age_of_Property if missing and Year_Built present
    if 'Age_of_Property' not in df.columns and 'Year_Built' in df.columns:
        current_year = pd.Timestamp.now().year
        df['Year_Built'] = pd.to_numeric(df['Year_Built'], errors='coerce')
        df['Age_of_Property'] = current_year - df['Year_Built']

    # Simple Amenities count if Amenities is string list
    if 'Amenities' in df.columns:
        df['Amenities_Count'] = df['Amenities'].astype(str).apply(lambda x: 0 if pd.isna(x) else len([t for t in x.split(',') if t.strip()!='']))

    # Nearby_Schools/Hospitals: if rating strings -> numeric
    for col in ['Nearby_Schools', 'Nearby_Hospitals', 'Public_Transport_Accessibility', 'Parking_Space']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Fill obvious duplicates drop
    df = df.drop_duplicates(subset=['ID']) if 'ID' in df.columns else df.drop_duplicates()

    return df

df = preprocess_basic(df)
print("After basic preprocess:", df.shape)

r = 0.08
t = 5
df['Future_Price_5Y'] = df['Price_in_Lakhs'] * ((1 + r) ** t)


df['Appreciation_pct_5y'] = (df['Future_Price_5Y'] - df['Price_in_Lakhs']) / df['Price_in_Lakhs']


median_ppsqft = df['Price_per_SqFt'].median()
df['Value_Buy'] = df['Price_per_SqFt'] <= median_ppsqft


def multi_factor_score(row):
    score = 0
    if row.get('BHK', 0) >= 3: score += 1
    if row.get('Furnished_Status','').lower().strip() in ['fully', 'fully furnished', 'fullyfurnished', 'fully-furnished']: score += 0.5
    if row.get('RERA', False) or ('RERA' in str(row.get('Availability_Status',''))): score += 0.5
    if row.get('Public_Transport_Accessibility', 0) >= 3: score += 0.5
    if row.get('Amenities_Count', 0) >= 3: score += 0.5
    return score


df['Multi_Factor_Score'] = df.apply(multi_factor_score, axis=1)
df['Good_Investment'] = ((df['Appreciation_pct_5y'] >= 0.20) | (df['Value_Buy']) | (df['Multi_Factor_Score'] >= 1.5)).astype(int)

# Drop intermediate columns with too many NaNs if needed - we'll decide later
display(df[['Price_in_Lakhs','Price_per_SqFt','Future_Price_5Y','Appreciation_pct_5y','Good_Investment']].head())

TARGET_CLASS = 'Good_Investment'
TARGET_REG = 'Future_Price_5Y'

features = [
    'State','City','Locality','Property_Type','BHK','Size_in_SqFt','Price_per_SqFt',
    'Age_of_Property','Furnished_Status','Nearby_Schools','Nearby_Hospitals',
    'Public_Transport_Accessibility','Parking_Space','Amenities_Count','Facing','Owner_Type'
]

features = [f for f in features if f in df.columns]
print("Using features:", features)

# Drop rows with target missing
df_model = df.dropna(subset=[TARGET_CLASS, TARGET_REG])
X = df_model[features]
y_class = df_model[TARGET_CLASS]
y_reg = df_model[TARGET_REG]

X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
    X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
)


numeric_features = X.select_dtypes(include=['int64','float64']).columns.tolist()
categorical_features = [c for c in features if c not in numeric_features]

print("Numeric:", numeric_features)
print("Categorical:", categorical_features)

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
], remainder='drop')


clf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))
])

clf_pipeline.fit(X_train, y_class_train)
y_pred = clf_pipeline.predict(X_test)
y_prob = clf_pipeline.predict_proba(X_test)[:,1]


acc = accuracy_score(y_class_test, y_pred)
prec = precision_score(y_class_test, y_pred, zero_division=0)
rec = recall_score(y_class_test, y_pred)
f1 = f1_score(y_class_test, y_pred)
roc = roc_auc_score(y_class_test, y_prob)

print("Classification metrics:")
print(f"Accuracy={acc:.4f}, Precision={prec:.4f}, Recall={rec:.4f}, F1={f1:.4f}, ROC_AUC={roc:.4f}")


reg_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
])

reg_pipeline.fit(X_train, y_reg_train)
y_reg_pred = reg_pipeline.predict(X_test)

rmse = mean_squared_error(y_reg_test, y_reg_pred, squared=False)
mae = mean_absolute_error(y_reg_test, y_reg_pred)
r2 = r2_score(y_reg_test, y_reg_pred)

print("Regression metrics:")
print(f"RMSE={rmse:.3f}, MAE={mae:.3f}, R2={r2:.3f}")

try:
    result = permutation_importance(reg_pipeline, X_test, y_reg_test, n_repeats=10, random_state=42, n_jobs=-1)
    importances = result.importances_mean
    # Need the preprocessed feature names
    # get feature names from transformer: numeric_features + onehot categories
    ohe = reg_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
    ohe_cols = []
    try:
        ohe_cols = ohe.get_feature_names_out(categorical_features).tolist()
    except Exception:
        ohe_cols = [f"ohe_{i}" for i in range(ohe.categories_.__len__())]
    preprocessed_feature_names = numeric_features + ohe_cols
    fi = pd.Series(importances, index=preprocessed_feature_names).sort_values(ascending=False).head(20)
    print("Top features (by permutation importance):")
    display(fi)
except Exception as e:
    print("Permutation importance failed:", e)


os.makedirs('models', exist_ok=True)
joblib.dump(clf_pipeline, 'models/realestate_clf.pkl')
joblib.dump(reg_pipeline, 'models/realestate_reg.pkl')
print("Saved models to models/")


if MLFLOW_AVAILABLE:
    mlflow.set_experiment("RealEstate-Investment-Advisor")
    with mlflow.start_run(run_name="rf_class_reg_run"):
        # Log params
        mlflow.log_param("clf", "RandomForestClassifier")
        mlflow.log_param("reg", "RandomForestRegressor")
        mlflow.log_param("growth_rate", r)

        # Log metrics
        mlflow.log_metric("clf_accuracy", acc)
        mlflow.log_metric("clf_precision", prec)
        mlflow.log_metric("clf_recall", rec)
        mlflow.log_metric("clf_f1", f1)
        mlflow.log_metric("clf_roc", roc)

        mlflow.log_metric("reg_rmse", rmse)
        mlflow.log_metric("reg_mae", mae)
        mlflow.log_metric("reg_r2", r2)

        # Log models
        mlflow.sklearn.log_model(clf_pipeline, "clf_pipeline")
        mlflow.sklearn.log_model(reg_pipeline, "reg_pipeline")

    print("MLflow run logged.")
else:
    print("Skipped MLflow logging (not installed).")


def predict_for_input(row_dict):

    X_in = pd.DataFrame([row_dict])
    clf_label = clf_pipeline.predict(X_in)[0]
    clf_prob = clf_pipeline.predict_proba(X_in)[0,1]
    reg_pred = reg_pipeline.predict(X_in)[0]
    return {'good_investment': int(clf_label), 'probability': float(clf_prob), 'predicted_future_price_lakhs': float(reg_pred)}

