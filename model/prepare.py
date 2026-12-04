import pandas as pd
import numpy as np

def load_clean(path) -> pd.DataFrame:

    # Читает сырой application_train и возвращает чистую модельную витрину

    df = pd.read_csv(path)

    # находка 2.0. dq_report.md: заглушка для пенсионеров и безработных
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    # находка 2.2 dq_report.md: значение вне справочника {F, M}
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)

    return df