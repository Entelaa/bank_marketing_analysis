import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("csv/bank-full.csv")

sns.countplot(x="Target", data=df)

plt.title("Distribution of Target")
plt.show()


#MOSHA VS Target
# krijo age groups
df['age_group'] = pd.cut(
    df['age'],
    bins=[18,30,40,50,60,100],
    labels=['18-30','30-40','40-50','50-60','60+']
)

# krijo përqindje
age_percent = pd.crosstab(
    df['age_group'],
    df['Target'],
    normalize='index'   # kjo jep përqindje
) * 100

# Numri i njerëzve
age_counts = pd.crosstab(
    df['age_group'],
    df['Target']
)

# Përqindja
age_percent = pd.crosstab(
    df['age_group'],
    df['Target'],
    normalize='index'
) * 100

# Bashkimi në një tabelë
age_summary = age_counts.copy()

age_summary['yes_%'] = age_percent['yes']

print(age_summary)

#JOB VS TARGET

job_counts = pd.crosstab(
    df['job'],
    df['Target']
)

job_percent = pd.crosstab(
    df['job'],
    df['Target'],
    normalize='index'
) * 100

job_summary = job_counts.copy()

job_summary['yes_%'] = job_percent['yes']
job_summary['no_%']=job_percent['no']

job_summary = job_summary.sort_values(
    by='yes_%',
    ascending=False
)

print(job_summary)

#Eudaction vs Target

edu_counts = pd.crosstab(
    df['education'],
    df['Target']
)

edu_percent = pd.crosstab(
    df['education'],
    df['Target'],
    normalize='index'
) * 100

edu_summary = edu_counts.copy()

edu_summary['yes_%'] = edu_percent['yes']
edu_summary['no_%'] = edu_percent['no']

edu_summary = edu_summary.sort_values(
    by='yes_%',
    ascending=False
)

print(edu_summary)

#month vs target

month_counts = pd.crosstab(
    df['month'],
    df['Target']
)

month_percent = pd.crosstab(
    df['month'],
    df['Target'],
    normalize='index'
) * 100

month_summary = month_counts.copy()

month_summary['yes_%'] = month_percent['yes']
month_summary['no_%'] = month_percent['no']

month_summary = month_summary.sort_values(
    by='yes_%',
    ascending=False
)

print(month_summary)

#Housing vs Target

housing_counts = pd.crosstab(
    df['housing'],
    df['Target']
)

housing_percent = pd.crosstab(
    df['housing'],
    df['Target'],
    normalize='index'
) * 100

housing_summary = housing_counts.copy()

housing_summary['yes_%'] = housing_percent['yes']
housing_summary['no_%'] = housing_percent['no']

print(housing_summary)

#loan vs Target

loan_counts = pd.crosstab(
    df['loan'],
    df['Target']
)

loan_percent = pd.crosstab(
    df['loan'],
    df['Target'],
    normalize='index'
) * 100

loan_summary = loan_counts.copy()

loan_summary['yes_%'] = loan_percent['yes']
loan_summary['no_%'] = loan_percent['no']

print(loan_summary)

#duration vs target


df['duration_group'] = pd.cut(
    df['duration'],
    bins=[0,100,200,300,600,5000],
    labels=[
        '0-100',
        '100-200',
        '200-300',
        '300-600',
        '600+'
    ]
)

duration_counts = pd.crosstab(
    df['duration_group'],
    df['Target']
)

duration_percent = pd.crosstab(
    df['duration_group'],
    df['Target'],
    normalize='index'
) * 100

duration_summary = duration_counts.copy()

duration_summary['yes_%'] = duration_percent['yes']
duration_summary['no_%'] = duration_percent['no']

print(duration_summary)

#Balance vs Target
df['balance_group'] = pd.cut(
    df['balance'],
    bins=[-10000,0,500,1000,5000,200000],
    labels=[
        'Negative',
        '0-500',
        '500-1000',
        '1000-5000',
        '5000+'
    ]
)

balance_counts = pd.crosstab(
    df['balance_group'],
    df['Target']
)

balance_percent = pd.crosstab(
    df['balance_group'],
    df['Target'],
    normalize='index'
) * 100

balance_summary = balance_counts.copy()

balance_summary['yes_%'] = balance_percent['yes']
balance_summary['no_%'] = balance_percent['no']

print(balance_summary)


import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10,8))

corr = df.corr(numeric_only=True)

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Matrix")

plt.show()