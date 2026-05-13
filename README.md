# 📊 Bank Marketing Analysis
 
A data analysis project on bank marketing campaign data, covering data preprocessing, exploratory data analysis (EDA), and MySQL database integration.
 
---
 
## 🔍 Overview
 
This project analyzes a bank marketing dataset to uncover patterns in customer behavior and campaign effectiveness. The pipeline includes data cleaning, visual exploration, and loading processed data into a MySQL database.
 
---
 
## 🛠️ Tech Stack
 
| Tool | Purpose |
|------|---------|
| Python | Core language |
| pandas | Data manipulation |
| matplotlib / seaborn | Data visualization |
| MySQL | Database storage |
| MySQL Workbench | DB design (`.mwb`) |
 
---
 
## 📁 Project Structure
 
```
bank_marketing_analysis/
├── bank-full.csv                   # Raw dataset
├── bank_preprocessed_testttt.csv   # Cleaned dataset
├── preprocessing.py                # Data cleaning & transformation
├── eda.py                          # Exploratory data analysis & charts
├── load_to_mysql.py                # Load data into MySQL database
└── infras.mwb                      # MySQL Workbench schema
```
 
---
 
## ⚙️ How to Run
 
### 1. Install dependencies
```bash
pip install pandas matplotlib seaborn mysql-connector-python
```
 
### 2. Preprocess the data
```bash
python preprocessing.py
```
 
### 3. Run exploratory analysis
```bash
python eda.py
```
 
### 4. Load into MySQL
```bash
python load_to_mysql.py
```
> Make sure MySQL is running and update connection credentials inside the script.
 
---
 
## 📈 Key Analysis
 
- Distribution of client age, job, and marital status
- Campaign outcome analysis (subscribed vs not subscribed)
- Correlation between contact frequency and success rate
- Data cleaning: handling missing values, encoding categorical variables
---
