"""AI-асистент аналітика: auto_eda, suggest_hypotheses, nl_query."""

import json
import os
import re
import time

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
client = None


def ask_llm(system_prompt, user_prompt, schema):
    global client
    if client is None:
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("Немає GEMINI_API_KEY у файлі .env (див. README)")
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"), http_options=types.HttpOptions(
            timeout=120_000, retry_options=types.HttpRetryOptions(attempts=1)))
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.2,
    )
    for attempt in range(6):
        try:
            response = client.models.generate_content(model=MODEL, contents=user_prompt, config=config)
            return json.loads(response.text)
        except errors.APIError as e:
            # повтор лише для тимчасових помилок сервера
            if e.code not in (429, 500, 503, 504) or attempt == 5:
                raise
            time.sleep(10 * (attempt + 1))


def check_df(df):
    if df.empty:
        raise ValueError("Датафрейм порожній, аналізувати нічого")


# ---------- 1. EDA ----------

EDA_SYSTEM = """Ти досвідчений продуктовий аналітик даних. Тобі дають профіль датасету,
який уже пораховано в Pandas. Твоє завдання полягає в тому, щоб інтерпретувати ці числа
для колеги-аналітика українською мовою.

Правила:
- Використовуй ЛИШЕ числа з профілю. Нічого не рахуй і не вигадуй самостійно.
- Посилайся на колонки тільки за точними назвами з профілю.
- Пиши конкретно: яка проблема, в якій колонці, наскільки вона серйозна, що з нею зробити.
- Якщо проблем у колонці немає, не згадуй її в issues.
- severity: high означає, що без виправлення аналіз дасть хибний результат;
  medium означає, що результат буде неточним; low означає косметичну проблему."""

EDA_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "summary": {"type": "STRING"},
        "issues": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "column": {"type": "STRING"},
                    "problem": {"type": "STRING"},
                    "severity": {"type": "STRING", "enum": ["high", "medium", "low"]},
                    "recommendation": {"type": "STRING"},
                },
                "required": ["column", "problem", "severity", "recommendation"],
            },
        },
        "key_distributions": {"type": "STRING"},
        "next_steps": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["summary", "issues", "key_distributions", "next_steps"],
}

ISO_DATE = r"^\d{4}-\d{2}-\d{2}( \d{2}:\d{2}(:\d{2})?)?$"


def profile_dataframe(df):
    check_df(df)
    columns = []
    for col in df.columns:
        s = df[col].dropna()
        info = {
            "column": col,
            "dtype": str(df[col].dtype),
            "missing": int(df[col].isna().sum()),
            "missing_pct": round(df[col].isna().mean() * 100, 2),
            "unique": int(s.nunique()),
        }
        if pd.api.types.is_numeric_dtype(s):
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            info.update(
                min=float(s.min()), p25=float(q1), median=float(s.median()), p75=float(q3),
                max=float(s.max()), mean=round(float(s.mean()), 4),
                negative_values=int((s < 0).sum()),
                iqr_outliers=int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()),
            )
        else:
            s = s.astype(str)
            info["top_values"] = {k: int(v) for k, v in s.value_counts().head(8).items()}
            info["variants_differing_only_by_case_or_spaces"] = int(s.nunique() - s.str.strip().str.lower().nunique())
            info["empty_strings"] = int((s.str.strip() == "").sum())
            dates = pd.to_datetime(s, errors="coerce", format="mixed")
            if dates.notna().mean() > 0.8:
                info["looks_like_datetime"] = True
                info["unparseable_dates"] = int(dates.isna().sum())
                info["non_iso_format_values"] = int((~s.str.match(ISO_DATE)).sum())
                info["date_min"] = str(dates.min())
                info["date_max"] = str(dates.max())
        columns.append(info)
    return {
        "rows": len(df),
        "columns_count": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns,
    }


def auto_eda(df, dataset_name="dataset"):
    profile = profile_dataframe(df)
    user_prompt = (
        f"Датасет: {dataset_name}\n"
        f"Профіль датасету (JSON):\n{json.dumps(profile, ensure_ascii=False, default=str)}\n\n"
        "Сформуй структурований EDA-звіт про якість даних і розподіли."
    )
    interpretation = ask_llm(EDA_SYSTEM, user_prompt, EDA_SCHEMA)
    for issue in interpretation["issues"]:
        issue["column_exists"] = issue["column"] in df.columns
    return {"profile": profile, "interpretation": interpretation}


def print_eda_report(report):
    p, it = report["profile"], report["interpretation"]
    print(f"Рядків: {p['rows']}, колонок: {p['columns_count']}, повних дублікатів: {p['duplicate_rows']}\n")
    table = pd.DataFrame(p["columns"])[["column", "dtype", "missing", "missing_pct", "unique"]]
    print(table.to_string(index=False), "\n")
    print("ВИСНОВОК LLM:", it["summary"], "\n")
    print("ПРОБЛЕМИ:")
    for i in it["issues"]:
        flag = "" if i["column_exists"] else "  [!] такої колонки немає в даних"
        print(f"  [{i['severity']}] {i['column']}: {i['problem']}{flag}\n      -> {i['recommendation']}")
    print("\nРОЗПОДІЛИ:", it["key_distributions"])
    print("\nНАСТУПНІ КРОКИ:")
    for step in it["next_steps"]:
        print("  -", step)


# ---------- 2. Гіпотези ----------

HYPOTHESES_SYSTEM = """Ти продуктовий аналітик. Тобі дають таблицю фактів, пораховану в Pandas
(середні значення метрик у сегментах, розмір сегмента, відношення до середнього по всіх даних,
розподіл подій за днями тижня і місяцями).

Твоє завдання полягає в тому, щоб запропонувати гіпотези, які варто перевірити аналітику.

Правила:
- Кожна гіпотеза спирається на конкретні факти з таблиці. Вкажи їхні id у полі fact_ids.
- У полі evidence наводь тільки числа з цих фактів. Можна також навести відношення двох
  чисел із цих фактів (наприклад, "у 2.1 рази"). Відсотки пиши як value*100 з одним знаком
  після коми. Нових чисел не вигадуй.
- Не пиши загальних фраз на кшталт "варто покращити маркетинг". Гіпотеза має пояснювати
  можливу причину відмінності і бути перевірюваною.
- Ігноруй сегменти з малим n (менше 50), якщо є кращі кандидати.
- Сегмент "unknown" означає пропуск у даних, а не реальну групу користувачів.
- Пиши українською."""

HYPOTHESES_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "hypotheses": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "hypothesis": {"type": "STRING"},
                    "evidence": {"type": "STRING"},
                    "fact_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
                    "how_to_check": {"type": "STRING"},
                    "priority": {"type": "STRING", "enum": ["high", "medium", "low"]},
                },
                "required": ["title", "hypothesis", "evidence", "fact_ids", "how_to_check", "priority"],
            },
        }
    },
    "required": ["hypotheses"],
}


def build_facts(df, date_col=None, min_n=30):
    segments = [c for c in df.select_dtypes(exclude=["number", "datetime"]).columns
                if 2 <= df[c].nunique() <= 20]
    metrics = [c for c in df.select_dtypes("number").columns if not c.endswith("id")]

    rows = []
    for m in metrics:
        rows.append({"segment": "ALL", "value": "ALL", "metric": m,
                     "mean": df[m].mean(), "n": len(df), "ratio_to_overall": 1.0})
    for seg in segments:
        sizes = df.groupby(seg).size()
        for m in metrics:
            for val, mean in df.groupby(seg)[m].mean().items():
                if sizes[val] >= min_n:
                    rows.append({"segment": seg, "value": str(val), "metric": m, "mean": mean,
                                 "n": int(sizes[val]), "ratio_to_overall": mean / df[m].mean()})
    if date_col:
        d = pd.to_datetime(df[date_col])
        for name, key in [("weekday", d.dt.day_name()), ("month", d.dt.to_period("M").astype(str))]:
            counts = key.value_counts()
            for val, cnt in counts.items():
                rows.append({"segment": f"{date_col}_{name}", "value": val, "metric": "row_count",
                             "mean": cnt, "n": int(cnt), "ratio_to_overall": cnt / counts.mean()})

    facts = pd.DataFrame(rows)
    facts["mean"] = facts["mean"].astype(float).round(4)
    facts["ratio_to_overall"] = facts["ratio_to_overall"].astype(float).round(2)
    facts.insert(0, "id", [f"F{i:03d}" for i in range(1, len(facts) + 1)])
    return facts


def verify_numbers(text, facts):
    """Повертає числа з тексту, яких немає серед вказаних фактів."""
    vals = list(facts["mean"]) + list(facts["mean"] * 100)
    allowed = vals + list(facts["n"]) + list(facts["ratio_to_overall"])
    allowed += [a / b for a in vals for b in vals if b] + [abs(a - b) for a in vals for b in vals]

    text = re.sub(r"\d{4}-\d{2}(-\d{2})?", " ", text)  # дати не перевіряємо
    bad = []
    for token in re.findall(r"(?<![\w.])-?\d+(?:[.,]\d+)?", text):
        x = float(token.replace(",", "."))
        if (x <= 10 and token.isdigit()) or 2020 <= x <= 2030:  # "у 2 рази", роки
            continue
        if not any(abs(x - a) <= max(0.06, abs(x) * 0.02) for a in allowed):
            bad.append(token)
    return bad


def suggest_hypotheses(df, date_col=None, n_hypotheses=7):
    check_df(df)
    facts = build_facts(df, date_col)
    user_prompt = (
        f"Таблиця фактів (CSV):\n{facts.to_csv(index=False)}\n"
        f"Запропонуй {n_hypotheses} гіпотез, відсортованих за пріоритетом."
    )
    hypotheses = ask_llm(HYPOTHESES_SYSTEM, user_prompt, HYPOTHESES_SCHEMA)["hypotheses"]
    for h in hypotheses:
        used = facts[facts["id"].isin(h["fact_ids"])]
        h["unverified_numbers"] = verify_numbers(h["evidence"], used) if len(used) else ["немає фактів"]
        h["verified"] = not h["unverified_numbers"]
    return {"facts": facts, "hypotheses": hypotheses}


def print_hypotheses(res):
    facts = res["facts"].set_index("id")
    for k, h in enumerate(res["hypotheses"], 1):
        status = "цифри перевірено" if h["verified"] else f"НЕ ПІДТВЕРДЖЕНО: {h['unverified_numbers']}"
        print(f"{k}. [{h['priority']}] {h['title']}  ({status})")
        print(f"   Гіпотеза: {h['hypothesis']}")
        print(f"   Цифри: {h['evidence']}")
        print(f"   Як перевірити: {h['how_to_check']}")
        ids = [i for i in h["fact_ids"] if i in facts.index]
        if ids:
            print("   Факти з Pandas:")
            print("   " + facts.loc[ids].to_string().replace("\n", "\n   "))
        print()


# ---------- 3. Питання природною мовою -> Pandas ----------

NL_SYSTEM = """Ти перекладаєш питання аналітика природною мовою у Pandas-код.

Дано датафрейм `df` (схема нижче). Доступні лише `df`, `pd` (pandas) і `np` (numpy).

Правила для коду:
- Код має покласти фінальну відповідь у змінну `result` (DataFrame, Series або число).
- Не використовуй import, файли, мережу, print, eval, exec. Не змінюй `df` на місці.
- Використовуй тільки колонки зі схеми і точні значення категорій зі схеми.
- Для "топ-N" сортуй за спаданням і бери head(N). Давай колонкам результату зрозумілі назви.
- Код має бути коротким і читабельним, бо аналітик перевірятиме логіку.

Якщо на питання неможливо відповісти з цих даних (немає потрібної колонки, питання не
стосується даних, питання беззмістовне), поверни can_answer=false, порожній code і
поясни причину в reason. Нічого не вигадуй.
Пояснення пиши українською."""

NL_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "can_answer": {"type": "BOOLEAN"},
        "reason": {"type": "STRING"},
        "code": {"type": "STRING"},
        "explanation": {"type": "STRING"},
    },
    "required": ["can_answer", "reason", "code", "explanation"],
}

FORBIDDEN = r"\b(import|open|exec|eval|__\w+__|os\.|sys\.|subprocess|to_csv|to_excel|to_pickle)\b"
SAFE_BUILTINS = {f.__name__: f for f in [len, round, min, max, sum, abs, sorted, list, dict, str, int,
                                         float, set, tuple, bool, range, zip, enumerate, isinstance]}


def describe_schema(df):
    lines = [f"Рядків: {len(df)}"]
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            lines.append(f"- {c} ({s.dtype}): від {s.min()} до {s.max()}")
        elif s.nunique() <= 15:
            lines.append(f"- {c} ({s.dtype}): значення {sorted(map(str, s.dropna().unique()))}")
        else:
            lines.append(f"- {c} ({s.dtype}): приклади {list(map(str, s.dropna().unique()[:5]))}")
    return "\n".join(lines)


def nl_query(df, question):
    check_df(df)
    out = ask_llm(NL_SYSTEM, f"Схема df:\n{describe_schema(df)}\n\nПитання: {question}", NL_SCHEMA)
    out["result"], out["error"] = None, None

    if not out["can_answer"]:
        out["error"] = f"LLM відмовилась: {out['reason']}"
    elif re.search(FORBIDDEN, out["code"]):
        out["error"] = "Код містить заборонені конструкції і не виконувався"
    else:
        scope = {"df": df.copy(), "pd": pd, "np": np}
        try:
            exec(out["code"], {"__builtins__": SAFE_BUILTINS}, scope)
            out["result"] = scope["result"]
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"

    print("Питання:", question)
    if out["code"]:
        print("Згенерований код:\n" + out["code"])
        print("Пояснення:", out["explanation"])
    if out["error"]:
        print("Результат: ПОМИЛКА ->", out["error"])
    else:
        print("Результат:")
        print(out["result"])
    return out
