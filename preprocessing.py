import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ============================================================
# 1. LEXIMI I DATASET-IT
# ============================================================
df = pd.read_csv("csv/bank-full.csv")
print("Shape origjinale:", df.shape)

# ============================================================
# 2. TRAJTIMI I OUTLIERS TE balance
# ============================================================
df = df[df["balance"] <= 100000].copy() # i hek rreshtat ku balanace osht ma e madhe se 10000

# log transform për balance
df["balance_log"] = np.sign(df["balance"]) * np.log1p(np.abs(df["balance"]))

# ============================================================
# 3. TRAJTIMI I pdays
# ============================================================
df["had_previous_contact"] = 0
df.loc[df["pdays"] != -1, "had_previous_contact"] = 1

df["pdays_clean"] = df["pdays"]
df.loc[df["pdays_clean"] == -1, "pdays_clean"] = 0

# ============================================================
# 4. HIQET poutcome
# ============================================================
df = df.drop(columns=["poutcome"])

# ============================================================
# 5. NORMALIZIM I EMRAVE TE job
# ============================================================
df["job"] = df["job"].replace("admin.", "admin")

# ============================================================
# 6. ENKODIM BINAR
# ============================================================
df["previous_binary"] = 0
df.loc[df["previous"] > 0, "previous_binary"] = 1

df["housing_encoded"] = df["housing"].map({"yes": 1, "no": 0})
df["loan_encoded"] = df["loan"].map({"yes": 1, "no": 0})
df["default_encoded"] = df["default"].map({"yes": 1, "no": 0})

# ============================================================
# 7. FEATURE ENGINEERING
# ============================================================
season_mapping = {
    "mar": "spring", "apr": "spring", "may": "spring",
    "jun": "summer", "jul": "summer", "aug": "summer",
    "sep": "autumn", "oct": "autumn", "nov": "autumn",
    "dec": "winter", "jan": "winter", "feb": "winter"
}
df["season"] = df["month"].map(season_mapping)

df["age_group"] = pd.cut(
    df["age"],
    bins=[18, 30, 50, 100],
    labels=["young", "middle", "old"],
    include_lowest=True
)

df["balance_group"] = pd.cut(
    df["balance"],
    bins=[-10000, 0, 2000, 10000, 200000],
    labels=["negative", "low", "medium", "high"],
    include_lowest=True
)

# ============================================================
# 8. IMPUTATION TE education
# ============================================================
education_data = df[df["education"] != "unknown"]

education_mode = education_data.groupby(["job", "age_group"], observed=True)["education"] \
    .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)

for i in df.index:
    if df.loc[i, "education"] == "unknown":
        key = (df.loc[i, "job"], df.loc[i, "age_group"])
        if key in education_mode.index:
            df.loc[i, "education"] = education_mode[key]
        else:
            df.loc[i, "education"] = "secondary"

# ============================================================
# 9. IMPUTATION TE job
# ============================================================
job_data = df[df["job"] != "unknown"]

job_mode = job_data.groupby(["age_group", "balance_group"], observed=True)["job"] \
    .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else np.nan)

for i in df.index:
    if df.loc[i, "job"] == "unknown":
        key = (df.loc[i, "age_group"], df.loc[i, "balance_group"])
        if key in job_mode.index:
            df.loc[i, "job"] = job_mode[key]
        else:
            df.loc[i, "job"] = "admin"

# ============================================================
# 10. TRAJTIMI I contact
# ============================================================
most_common_contact = df[df["contact"] != "unknown"]["contact"].mode()[0]

for i in df.index:
    if df.loc[i, "contact"] == "unknown":
        if df.loc[i, "pdays"] == -1:
            df.loc[i, "contact"] = "no_contact"
        else:
            df.loc[i, "contact"] = most_common_contact

# ============================================================
# 11. FILTRIMI I campaign DHE HEQJA E duration
# duration hiqet për të shmangur data leakage
# ============================================================


# ============================================================
# 12. ENKODIM ORDINAL I balance_group
# ============================================================
balance_map = {
    "negative": 0,
    "low": 1,
    "medium": 2,
    "high": 3
}
df["balance_group_encoded"] = df["balance_group"].map(balance_map)

# ============================================================
# 13. ENKODIMI I TARGET
# ============================================================
df["Target"] = df["Target"].map({"yes": 1, "no": 0})
df_cluster = df.copy()
# ============================================================
# 14. ONE-HOT ENCODING-kolona numerike binare
# ============================================================
categorical_cols = ["job", "marital", "education", "contact", "season"]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ============================================================
# 15. HEQJA E KOLONAVE ORIGJINALE QË NUK DUHEN
# ============================================================
cols_to_drop = [
    "month", "housing", "loan", "default",
    "pdays", "previous", "balance",
    "age_group", "balance_group"
]

for col in cols_to_drop:
    if col in df.columns:
        df = df.drop(columns=[col])

print("Shape pas preprocessing:", df.shape)

# ============================================================
# 16. NDARJA NE X DHE y
# ============================================================
X = df.drop(columns=["Target"])
y = df["Target"]

# ============================================================
# 17. TRAIN / TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train rows:", X_train.shape[0])
print("Test rows:", X_test.shape[0])
print("Train target:", y_train.value_counts().to_dict())
print("Test target:", y_test.value_counts().to_dict())

# ============================================================
# 18. STANDARDIZIM
# vetëm pas split-it
# ============================================================
num_cols = [
    "age", "balance_log", "campaign", "previous_binary",
    "pdays_clean", "had_previous_contact",
    "housing_encoded", "loan_encoded", "default_encoded",
    "balance_group_encoded", "day"
]

real_num_cols = []
for col in num_cols:
    if col in X_train.columns:
        real_num_cols.append(col)

scaler = StandardScaler()

X_train[real_num_cols] = scaler.fit_transform(X_train[real_num_cols])
X_test[real_num_cols] = scaler.transform(X_test[real_num_cols])


# ============================================================
# 20. GRADIENT BOOSTING CLASSIFIER
# ============================================================
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn import linear_model
# krijimi i modelit
model = HistGradientBoostingClassifier(
    class_weight='balanced',
    max_iter=150,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))

# ============================================================
# 21.Linear Regression
# ============================================================

print("\n" + "="*55)
print("LINEAR REGRESSION")
print("="*55)



from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import (mean_squared_error, r2_score,
    mean_absolute_percentage_error)


regr=linear_model.LinearRegression()
regr.fit(X_train,y_train)
reg_pred=regr.predict(X_test)


print("Mean Absolute error: ", mae(y_test,reg_pred))
print("Mean Square error: ", mean_squared_error(y_test,reg_pred))

rmse = np.sqrt(mean_squared_error(y_test, reg_pred))
print("RMSE:", rmse)
print("R2 Score:", r2_score(y_test, reg_pred))


import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

print("\n" + "="*55)
print("SEGMENTIM + CLUSTERING BRENDA GRUPEVE")
print("="*55)

# ============================================================
# 1. HIQ TARGET
# ============================================================

if "Target" in df_cluster.columns:
    df_cluster = df_cluster.drop(columns=["Target"])

# ============================================================
# 2. RUAJ ORIGJINALET
# ============================================================

job_orig    = df_cluster["job"].copy()
season_orig = df_cluster["season"].copy()

# ============================================================
# 3. ENCODING
# ============================================================

edu_map = {
    "primary": 1,
    "secondary": 2,
    "tertiary": 3
}

df_cluster["education_enc"] = (
    df_cluster["education"]
    .map(edu_map)
    .astype(float)
)

# ============================================================
# 4. BALANCE LOG
# ============================================================

df_cluster["balance_log"] = (
    np.sign(df_cluster["balance"])
    * np.log1p(np.abs(df_cluster["balance"]))
)

# ============================================================
# 5. FORMIMI I GRUPEVE SIPAS MOSHES
# ============================================================

df_cluster["life_stage"] = pd.cut(
    df_cluster["age"],
    bins=[0, 25, 60, 120],
    labels=["Student", "Punetor", "Pensioner"]
)

print("\n=== SHPERNDARJA E GRUPEVE ===")
print(df_cluster["life_stage"].value_counts())

# ============================================================
# 6. FEATURES PER CLUSTERING
# ============================================================

cluster_features = [
    "balance_log",
    "education_enc"
]

# do ruajmë cluster-at këtu
df_cluster["sub_cluster"] = -1

# ============================================================
# 7. CLUSTERING BRENDA ÇDO GRUPI
# ============================================================

for stage in ["Student", "Punetor", "Pensioner"]:

    print("\n" + "="*40)
    print(f"CLUSTERING — {stage}")
    print("="*40)

    sub_idx = df_cluster[
        df_cluster["life_stage"] == stage
    ].index

    sub_data = df_cluster.loc[
        sub_idx,
        cluster_features
    ].dropna()

    if len(sub_data) < 10:
        print("Jo mjaftueshëm të dhëna")
        continue

    # scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(sub_data)

    # KMeans
    kmeans = KMeans(
        n_clusters=2,
        init="k-means++",
        n_init=20,
        random_state=42,
        max_iter=50 #saher iterojne per me arrit konvergjencen
    )

    labels = kmeans.fit_predict(X_scaled)

    df_cluster.loc[
        sub_data.index,
        "sub_cluster"
    ] = labels

    # ========================================================
    # PROFILI
    # ========================================================

    print("\n=== PROFILI ===")

    profile = (
        df_cluster.loc[sub_data.index]
        .groupby("sub_cluster")[
            ["age", "balance_log", "education_enc"]
        ]
        .mean()
        .round(2)
    )

    print(profile)

    # ========================================================
    # SIZE
    # ========================================================

    print("\n=== SIZE ===")

    sizes = (
        df_cluster.loc[sub_data.index]
        ["sub_cluster"]
        .value_counts()
        .sort_index()
    )

    print(sizes)

    # ========================================================
    # JOB DOMINANT
    # ========================================================

    print("\n=== JOB DOMINANT ===")

    for c in sorted(sizes.index):

        idx = df_cluster[
            (df_cluster["life_stage"] == stage) &
            (df_cluster["sub_cluster"] == c)
        ].index

        top_jobs = (
            job_orig.loc[idx]
            .value_counts()
            .head(3)
        )

        print(f"Cluster {c}: {top_jobs.to_dict()}")

    # ========================================================
    # SEASON DOMINANT
    # ========================================================

    print("\n=== SEZON DOMINANT ===")

    for c in sorted(sizes.index):

        idx = df_cluster[
            (df_cluster["life_stage"] == stage) &
            (df_cluster["sub_cluster"] == c)
        ].index

        top_season = (
            season_orig.loc[idx]
            .value_counts()
        )

        print(f"Cluster {c}: {top_season.to_dict()}")

