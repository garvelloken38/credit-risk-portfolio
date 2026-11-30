import pandas as pd
import numpy as np

KEY_FIELDS = ["TARGET", "AMT_CREDIT", "AMT_INCOME_TOTAL", "DAYS_BIRTH"]


def psi(expected, actual, col, bins = 10):

    quantiles = np.linspace(0, 1, bins + 1)

    bin_edges = np.quantile(expected[col], quantiles)
    bin_edges = np.unique(bin_edges)
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf

    train = pd.cut(expected[col], bin_edges).value_counts()
    test = pd.cut(actual[col], bin_edges).value_counts()

    train = train.apply(lambda x: 0.0001 if x == 0 else x)
    test = test.apply(lambda x: 0.0001 if x == 0 else x)

    train = train / sum(train)
    test = test / sum(test)

    psi = 0

    for i in train.index:
        psi += (test.loc[i] - train.loc[i]) * np.log(test.loc[i] / train.loc[i])

    return psi



def build_checks(bureau = None, valid_ids = None, test_df = None) -> list[dict]:
    
    # Каталог контролей
    # bureau и valid_ids нужны только для контроля №12"

    return [
        # №1 — дубли ID клиента
        {"id": 1, "name": "Дубли ID клиента", "category": "Уникальность", "severity": "Critical",
         "measure": lambda d: int(d["SK_ID_CURR"].duplicated().sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №2 — пропуски в ключевых полях (строка плохая, если пропуск в любом из них)
        {"id": 2, "name": "Пропуски в ключевых полях", "category": "Полнота", "severity": "Critical",
         "measure": lambda d: int(d[KEY_FIELDS].isna().any(axis=1).sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0.1 else "PASS"},

        # №3 — поля с долей пропусков > 30%. Единица нарушения — колонка
        {"id": 3, "name": "Поля с долей пропусков > 30%", "category": "Полнота", "severity": "Warning",
         "measure": lambda d: int( ( d.drop(columns=[c for c in KEY_FIELDS if c in d]).isna().mean() > 0.3 ).sum() ),
         "base": lambda d: d.shape[1] - len([c for c in KEY_FIELDS if c in d]),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS",
         "detail": lambda d: ", ".join(d.drop(columns=[c for c in KEY_FIELDS if c in d]).isna().mean().loc[lambda s: s > 0.30].sort_values(ascending = False).index)},

        # №4 — возраст 18–70 лет
        {"id": 4, "name": "Возраст вне диапазона 18–70", "category": "Валидность", "severity": "Critical",
         "measure": lambda d: int(((d["DAYS_BIRTH"] / -365.25 < 18)
                                   | (d["DAYS_BIRTH"] / -365.25 > 70)).sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №5 — DAYS_EMPLOYED: либо стаж ≤ 50 лет, либо заглушка 365243
        {"id": 5, "name": "Некорректный DAYS_EMPLOYED", "category": "Валидность", "severity": "Critical",
         "measure": lambda d: int( ( ~( ((d["DAYS_EMPLOYED"] <= 0) & (d["DAYS_EMPLOYED"] / -365.25 <= 50)) | (d["DAYS_EMPLOYED"] == 365243) ) ).sum() ),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №6 — TARGET только {0, 1}
        {"id": 6, "name": "TARGET вне {0, 1}", "category": "Справочник", "severity": "Critical",
         "measure": lambda d: int((~d["TARGET"].isin([0, 1])).sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №7 — CODE_GENDER только {F, M}
        {"id": 7, "name": "CODE_GENDER вне справочника", "category": "Справочник", "severity": "Warning",
         "measure": lambda d: int((~d["CODE_GENDER"].isin(["F", "M"])).sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №8 — флаги владения только {Y, N}
        {"id": 8, "name": "Флаги car/realty вне {Y, N}", "category": "Справочник", "severity": "Warning",
         "measure": lambda d: int( ( ~d["FLAG_OWN_CAR"].isin(["Y", "N"]) | ~d["FLAG_OWN_REALTY"].isin(["Y", "N"]) ).sum() ),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №9 — суммы строго положительные
        {"id": 9, "name": "Неположительные суммы", "category": "Валидность", "severity": "Critical",
         "measure": lambda d: int( (d[["AMT_CREDIT", "AMT_INCOME_TOTAL", "AMT_GOODS_PRICE"]] <= 0).any(axis=1).sum() ),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №10 — соотношение кредита и цены товара в [0.5; 1.5]
        {"id": 10, "name": "Кредит сильно расходится с ценой товара", "category": "Согласованность", "severity": "Warning",
         "measure": lambda d: int( ( (d["AMT_CREDIT"] / d["AMT_GOODS_PRICE"] < 0.5) | (d["AMT_CREDIT"] / d["AMT_GOODS_PRICE"] > 1.5) ).sum() ),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 1 else "PASS"},

        # №11 — дети и члены семьи в разумных пределах
        {"id": 11, "name": "Нереалистичный состав семьи", "category": "Валидность", "severity": "Warning",
         "measure": lambda d: int(((d["CNT_CHILDREN"] < 0) | (d["CNT_CHILDREN"] > 15)
                                   | (d["CNT_FAM_MEMBERS"] < 1)).sum()),
         "base": lambda d: len(d),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №12 — каждый клиент bureau существует в application (train+test)
        {"id": 12, "name": "Сироты в bureau", "category": "Согласованность", "severity": "Critical",
         "measure": lambda d: None if bureau is None else int( ( ~bureau["SK_ID_CURR"].isin(valid_ids) ).sum() ),
         "base": lambda d: 0 if bureau is None else len(bureau),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS"},

        # №13 - расчёт PSI по ключевым полям
        {"id": 13, "name": "Сдвиг распределений train и test", "category": "Стабильность","severity": "Warning",
         "measure": lambda d: None if test_df is None else int(sum(psi(d, test_df, c) > 0.1 for c in KEY_FIELDS[1:])),
         "base": lambda d: 0 if test_df is None else len(KEY_FIELDS[1:]),
         "threshold": lambda x: "FAIL" if x > 0 else "PASS",
         "detail": lambda d: "" if test_df is None else ", ".join(f"{c}: {psi(d, test_df, c):.3f}" for c in KEY_FIELDS[1:])}
    ]

def run_checks(df, checks):
    results = []
    for check in checks:
        bad = check["measure"](df)
        if bad is None:                       # данных для контроля нет
            status, pct = "SKIP", None
        else:
            total = check["base"](df)
            pct = round(bad / total * 100, 4) if total else 0.0
            status = check["threshold"](pct)
        results.append({
            "id": check["id"], "название": check["name"],
            "категория": check["category"], "критичность": check["severity"],
            "статус": status, "число нарушений": bad, "доля нарушений в %": pct,
            "детали": check["detail"](df) if "detail" in check else "",
        })
    return pd.DataFrame(results)