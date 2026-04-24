import pandas as pd
from sqlalchemy import create_engine, text

df = pd.read_csv("../csv/bank-full.csv")

df = df.reset_index().rename(columns={"index": "client_id"})
df["client_id"] = df["client_id"] + 1

engine = create_engine(
    "mysql+pymysql://root:Entela12.@localhost/bank_dashboard"
)

with engine.connect() as conn:

    # disable foreign keys
    conn.execute(text("SET FOREIGN_KEY_CHECKS=0"))

    clients = df[["client_id","age","job","marital","education"]]

    finance = df[
        ["client_id","default","balance","housing","loan"]
    ]

    campaign = df[
        ["client_id","contact","day","month",
         "duration","campaign","pdays",
         "previous","poutcome"]
    ]

    response = df[["client_id","Target"]]

    clients.to_sql(
        "clients",
        con=engine,
        if_exists="replace",
        index=False
    )

    finance.to_sql(
        "finance",
        con=engine,
        if_exists="replace",
        index=False
    )

    campaign.to_sql(
        "campaign",
        con=engine,
        if_exists="replace",
        index=False
    )

    response.to_sql(
        "response",
        con=engine,
        if_exists="replace",
        index=False
    )

    # enable again
    conn.execute(text("SET FOREIGN_KEY_CHECKS=1"))

print("Tabelat u mbushen me sukses.")