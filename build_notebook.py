"""Generates main.ipynb from the cell sources below (keeps the notebook diff-friendly)."""
import nbformat as nbf

md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells = [
md("""# Véleményelemzés az IMDB adathalmazon: TF-IDF baseline vs. finomhangolt DistilBERT

**Futtatás:** Colab → Futtatókörnyezet → Futtatókörnyezet típusának módosítása → **T4 GPU**, majd *Futtatókörnyezet → Összes futtatása*.
A teljes futás kb. 40 perc. A végén a `results.zip` automatikusan letöltődik.

A `SMOKE = True` beállítás apró részhalmazon, CPU-n is lefuttatja a teljes pipeline-t (kódellenőrzéshez)."""),

code("""# Csomagok (Colabban a legtöbb előre telepítve van)
# Rögzített verziók: ezekkel lett tesztelve (transformers 5.x-ben a warmup_ratio helyett warmup_steps float arány)
!pip -q install "transformers==5.26.0" "datasets==5.2.0" "accelerate>=1.0" optuna"""),

md("## 0. Konfiguráció és környezet"),
code("""import os, time, json, re, random, platform
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt, seaborn as sns
import transformers, datasets, sklearn, optuna
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding,
                          TrainingArguments, Trainer, EarlyStoppingCallback, set_seed)

SMOKE = os.environ.get("SMOKE", "0") == "1"   # True: apró részhalmaz, CPU-s kódellenőrzés

CONFIG = {
    "seed": 42,
    "model_name": "distilbert/distilbert-base-uncased",
    "max_length": 256,
    "val_fraction": 0.1,
    "default_hparams": {"learning_rate": 2e-5, "per_device_train_batch_size": 16, "weight_decay": 0.01,
                        "warmup_ratio": 0.1, "num_train_epochs": 2},
    "hpo": {"n_trials": 6, "train_n": 3000, "val_n": 1000, "epochs": 1},
    "ablation_max_lengths": [128],          # a 256-os pont az alapfutás
    "learning_curve_fractions": [0.01, 0.10],  # a 100%-os pont az alapfutás
    "small_data_epochs": 5,
    "baseline_grid": {"tfidf__ngram_range": [(1, 1), (1, 2)], "clf__C": [0.1, 1, 10]},
    "cv_folds": 3,
    "results_dir": "results",
}
if SMOKE:
    CONFIG.update(default_hparams={**CONFIG["default_hparams"], "num_train_epochs": 1},
                  hpo={"n_trials": 2, "train_n": 100, "val_n": 50, "epochs": 1},
                  small_data_epochs=1, cv_folds=2)

RES = CONFIG["results_dir"]; FIG = f"{RES}/figures"
os.makedirs(FIG, exist_ok=True)
set_seed(CONFIG["seed"])
DEVICE_GPU = torch.cuda.is_available()
print("GPU:", torch.cuda.get_device_name(0) if DEVICE_GPU else "nincs (CPU)")
print({m.__name__: m.__version__ for m in [torch, transformers, datasets, sklearn, optuna]}, platform.python_version())
if not DEVICE_GPU and not SMOKE:
    print("FIGYELEM: nincs GPU! Állítsd T4 GPU-ra a futtatókörnyezetet, különben órákig fut.")"""),

md("## 1. Adat: betöltés, felosztás, tisztítás, feltáró elemzés"),
code("""def clean(batch):
    \"\"\"<br /> HTML-tagek cseréje szóközre (mindkét modellnél azonos előfeldolgozás).\"\"\"
    return {"text": [re.sub(r"<br\\s*/?>", " ", t) for t in batch["text"]]}

def get_subset(ds, fraction, seed=CONFIG["seed"]):
    \"\"\"Rétegzett részhalmaz a megadott arányban (tanulási görbéhez).\"\"\"
    if fraction >= 1.0:
        return ds
    return ds.train_test_split(train_size=fraction, stratify_by_column="label", seed=seed)["train"]

raw = load_dataset("stanfordnlp/imdb")
raw = raw.map(clean, batched=True)
split = raw["train"].train_test_split(test_size=CONFIG["val_fraction"], stratify_by_column="label", seed=CONFIG["seed"])
train_ds, val_ds, test_ds = split["train"], split["test"], raw["test"]
if SMOKE:
    train_ds = get_subset(train_ds, 400 / len(train_ds)); val_ds = get_subset(val_ds, 100 / len(val_ds))
    test_ds = get_subset(test_ds, 300 / len(test_ds))
print(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}  (a test csak a végső kiértékeléshez)")"""),

code("""tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
train_lens = np.array([len(x) for x in tokenizer(list(train_ds["text"]), truncation=False)["input_ids"]])
test_lens = np.array([len(x) for x in tokenizer(list(test_ds["text"]), truncation=False)["input_ids"]])

eda = {
    "train_pos_ratio": float(np.mean(list(train_ds["label"]))),
    "test_pos_ratio": float(np.mean(list(test_ds["label"]))),
    "median_tokens": float(np.median(train_lens)),
    "mean_tokens": float(np.mean(train_lens)),
    "share_gt_256": float(np.mean(train_lens > 256)),
    "share_gt_512": float(np.mean(train_lens > 512)),
}
print(json.dumps(eda, indent=1))

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(np.clip(train_lens, 0, 1500), bins=60, color="#4C72B0")
for x, c in [(128, "gray"), (256, "orange"), (512, "red")]:
    ax.axvline(x, color=c, ls="--", label=f"{x} token")
ax.set(xlabel="Kritika hossza (DistilBERT token, 1500-nál levágva)", ylabel="Darab", title="Szöveghossz-eloszlás (train)")
ax.legend(); fig.tight_layout(); fig.savefig(f"{FIG}/length_hist.png", dpi=150); plt.show()"""),

md("## 2. Hagyományos baseline: TF-IDF + logisztikus regresszió / Naive Bayes"),
code("""METRICS = []

def score(name, setting, y_true, y_pred, train_time, n_params=None):
    \"\"\"Kiszámolja a metrikákat, és hozzáadja a METRICS listához (→ metrics.csv).\"\"\"
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary")
    row = {"model": name, "setting": setting, "accuracy": accuracy_score(y_true, y_pred), "precision": p,
           "recall": r, "f1": f1, "train_time_s": round(train_time, 1), "n_params": n_params}
    METRICS.append(row); pd.DataFrame(METRICS).to_csv(f"{RES}/metrics.csv", index=False)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return row

def plot_cm(y_true, y_pred, title, path):
    \"\"\"Konfúziós mátrix ábra mentése.\"\"\"
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["neg", "pos"], yticklabels=["neg", "pos"], ax=ax)
    ax.set(xlabel="Prediktált", ylabel="Valós", title=title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.show()

def train_baseline(texts, labels, clf, grid=None):
    \"\"\"TF-IDF + osztályozó pipeline tanítása; grid esetén GridSearchCV F1-re.\"\"\"
    pipe = Pipeline([("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=100_000)), ("clf", clf)])
    t0 = time.time()
    if grid:
        gs = GridSearchCV(pipe, grid, cv=CONFIG["cv_folds"], scoring="f1", n_jobs=-1).fit(texts, labels)
        return gs.best_estimator_, gs.best_params_, time.time() - t0
    return pipe.fit(texts, labels), None, time.time() - t0

y_test = np.array(list(test_ds["label"]))
logreg, best_lr_params, t_lr = train_baseline(list(train_ds["text"]), list(train_ds["label"]), LogisticRegression(max_iter=1000), CONFIG["baseline_grid"])
print("Legjobb LogReg paraméterek (CV):", best_lr_params)
pred_lr = logreg.predict(list(test_ds["text"]))
score("TF-IDF + LogReg", str(best_lr_params), y_test, pred_lr, t_lr)
plot_cm(y_test, pred_lr, "TF-IDF + LogReg", f"{FIG}/confusion_logreg.png")

nb, _, t_nb = train_baseline(list(train_ds["text"]), list(train_ds["label"]), MultinomialNB())
pred_nb = nb.predict(list(test_ds["text"]))
score("TF-IDF + MultinomialNB", "alap", y_test, pred_nb, t_nb)"""),

md("## 3. DistilBERT finomhangolás"),
code("""collator = DataCollatorWithPadding(tokenizer)
ID2LABEL = {0: "NEGATIVE", 1: "POSITIVE"}; LABEL2ID = {v: k for k, v in ID2LABEL.items()}

def tokenize(ds, max_length):
    \"\"\"Tokenizálás levágással (a padding dinamikusan, a collatorban történik).\"\"\"
    return ds.map(lambda b: tokenizer(b["text"], truncation=True, max_length=max_length), batched=True, remove_columns=["text"])

def model_init():
    \"\"\"Friss előtanított DistilBERT osztályozó fejjel (minden futás/HPO-próba ebből indul).\"\"\"
    return AutoModelForSequenceClassification.from_pretrained(CONFIG["model_name"], num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID)

def compute_metrics(eval_pred):
    \"\"\"Accuracy és F1 a validációs halmazon.\"\"\"
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    return {"accuracy": accuracy_score(labels, preds), "f1": precision_recall_fscore_support(labels, preds, average="binary")[2]}

def make_trainer(train, val, out_dir, hp, early_stop=True):
    \"\"\"Trainer összeállítása a megadott hiperparaméterekkel.\"\"\"
    args = TrainingArguments(
        output_dir=out_dir, learning_rate=hp["learning_rate"], per_device_train_batch_size=hp["per_device_train_batch_size"],
        per_device_eval_batch_size=128, num_train_epochs=hp["num_train_epochs"], weight_decay=hp["weight_decay"],
        warmup_steps=hp["warmup_ratio"], eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="f1", fp16=DEVICE_GPU, logging_steps=50,
        report_to="none", seed=CONFIG["seed"])
    cbs = [EarlyStoppingCallback(early_stopping_patience=1)] if early_stop else []
    return Trainer(model_init=model_init, args=args, train_dataset=train, eval_dataset=val,
                   data_collator=collator, compute_metrics=compute_metrics, callbacks=cbs)

def run_transformer(name, setting, train, hp, max_length, out_dir):
    \"\"\"Tanítás train-en, modellválasztás val-on, végső mérés a test halmazon. Visszaadja (trainer, test_pred).\"\"\"
    tr, va, te = tokenize(train, max_length), tokenize(val_ds, max_length), tokenize(test_ds, max_length)
    trainer = make_trainer(tr, va, out_dir, hp)
    t0 = time.time(); trainer.train(); t = time.time() - t0
    pred = trainer.predict(te).predictions.argmax(-1)
    n_params = sum(p.numel() for p in trainer.model.parameters())
    score(name, setting, y_test, pred, t, n_params)
    return trainer, pred

HP_DEFAULT = CONFIG["default_hparams"]
bert, pred_bert = run_transformer("DistilBERT", f"alapértelmezett, max_len={CONFIG['max_length']}", train_ds, HP_DEFAULT, CONFIG["max_length"], "ckpt/default")
plot_cm(y_test, pred_bert, "DistilBERT (alap)", f"{FIG}/confusion_distilbert.png")
pd.DataFrame({"label": y_test, "pred_distilbert": pred_bert, "pred_logreg": pred_lr}).to_csv(f"{RES}/test_preds.csv", index=False)"""),

code("""def plot_loss(log_history, path):
    \"\"\"Train és validációs loss a Trainer log_history-jából.\"\"\"
    tr = [(h["epoch"], h["loss"]) for h in log_history if "loss" in h]
    ev = [(h["epoch"], h["eval_loss"]) for h in log_history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(7, 4))
    if tr: ax.plot(*zip(*tr), label="train loss", alpha=.8)
    if ev: ax.plot(*zip(*ev), "o-", label="val loss")
    ax.set(xlabel="Epoch", ylabel="Loss", title="DistilBERT tanulási görbe (loss)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.show()

plot_loss(bert.state.log_history, f"{FIG}/loss_curve.png")
pd.DataFrame(bert.state.log_history).to_csv(f"{RES}/log_history_default.csv", index=False)"""),

md("## 4. Hiperparaméter-optimalizálás (Optuna, csak a validációs halmazon)"),
code("""hpo_cfg = CONFIG["hpo"]
hpo_train = tokenize(get_subset(train_ds, hpo_cfg["train_n"] / len(train_ds)), CONFIG["max_length"])
hpo_val = tokenize(get_subset(val_ds, min(1.0, hpo_cfg["val_n"] / len(val_ds))), CONFIG["max_length"])

def objective(trial):
    \"\"\"Egy HPO-próba: friss modell, 1 epoch a részhalmazon, val F1 a cél.\"\"\"
    hp = {"learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
          "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [16, 32]),
          "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 0.01, 0.1]),
          "warmup_ratio": trial.suggest_categorical("warmup_ratio", [0.0, 0.1]),
          "num_train_epochs": hpo_cfg["epochs"]}
    tr = make_trainer(hpo_train, hpo_val, f"ckpt/hpo_{trial.number}", hp, early_stop=False)
    tr.train()
    return tr.evaluate()["eval_f1"]

study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=CONFIG["seed"]))
t0 = time.time(); study.optimize(objective, n_trials=hpo_cfg["n_trials"]); t_hpo = time.time() - t0
trials = study.trials_dataframe()[["number", "value", "params_learning_rate", "params_per_device_train_batch_size",
                                   "params_weight_decay", "params_warmup_ratio", "duration"]].rename(columns={"value": "val_f1"})
trials["duration"] = trials["duration"].dt.total_seconds().round(1)
trials.to_csv(f"{RES}/hpo_trials.csv", index=False)
print(trials.to_string(index=False)); print("Legjobb:", study.best_params, "val F1 =", round(study.best_value, 4), f"({t_hpo:.0f}s)")

fig, ax = plt.subplots(figsize=(6, 4))
sc = ax.scatter(trials["params_learning_rate"], trials["val_f1"], c=trials["params_per_device_train_batch_size"], cmap="viridis", s=60)
ax.set(xlabel="learning rate", ylabel="val F1", title="Optuna próbák"); ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0)); fig.colorbar(sc, label="batch size")
fig.tight_layout(); fig.savefig(f"{FIG}/hpo_trials.png", dpi=150); plt.show()"""),

code("""# A legjobb beállítással újratanítás a teljes train halmazon (az alapfutással azonos epochszámmal), mérés a test halmazon
HP_BEST = {**study.best_params, "num_train_epochs": HP_DEFAULT["num_train_epochs"]}
bert_best, pred_best = run_transformer("DistilBERT", f"HPO után {json.dumps(study.best_params)}", train_ds, HP_BEST, CONFIG["max_length"], "ckpt/best")
plot_cm(y_test, pred_best, "DistilBERT (HPO után)", f"{FIG}/confusion_distilbert_hpo.png")

# A jobb (val F1 alapján) DistilBERT mentése
best_trainer = bert_best if bert_best.evaluate()["eval_f1"] >= bert.evaluate()["eval_f1"] else bert
best_trainer.save_model(f"{RES}/best_model")"""),

code("""# max_length abláció (1 epoch; a 256-os pont az alapfutás)
for ml in CONFIG["ablation_max_lengths"]:
    run_transformer("DistilBERT", f"abláció max_len={ml}, 1 epoch", train_ds, {**HP_DEFAULT, "num_train_epochs": 1}, ml, f"ckpt/abl_{ml}")"""),

md("## 5. Kreatív kísérlet: tanulási görbe kevés adattal\nMennyi címkézett adat kell ahhoz, hogy az előtanított modell megérje a GPU-t?"),
code("""lc = [{"model": "TF-IDF + LogReg", "train_n": len(train_ds), "f1": METRICS[0]["f1"]},
      {"model": "DistilBERT", "train_n": len(train_ds), "f1": METRICS[2]["f1"]}]
for frac in CONFIG["learning_curve_fractions"]:
    sub = get_subset(train_ds, frac)
    t0 = time.time(); m = clone(logreg).fit(list(sub["text"]), list(sub["label"])); t = time.time() - t0  # CV-ben talált legjobb beállítás
    lc.append({"model": "TF-IDF + LogReg", "train_n": len(sub), "f1": score("TF-IDF + LogReg", f"tanulási görbe {frac:.0%}", y_test, m.predict(list(test_ds["text"])), t)["f1"]})
    run_transformer("DistilBERT", f"tanulási görbe {frac:.0%}", sub, {**HP_DEFAULT, "num_train_epochs": CONFIG["small_data_epochs"]}, CONFIG["max_length"], f"ckpt/lc_{frac}")
    lc.append({"model": "DistilBERT", "train_n": len(sub), "f1": METRICS[-1]["f1"]})
lc = pd.DataFrame(lc).sort_values(["model", "train_n"]); lc.to_csv(f"{RES}/learning_curve.csv", index=False); print(lc)

fig, ax = plt.subplots(figsize=(7, 4))
for name, g in lc.groupby("model"):
    ax.plot(g["train_n"], g["f1"], "o-", label=name)
ax.set(xscale="log", xlabel="Tanító minták száma (log)", ylabel="Test F1", title="Tanulási görbe"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{FIG}/learning_curve.png", dpi=150); plt.show()"""),

md("## 6. Hibaelemzés"),
code("""NEG = re.compile(r"\\b(not|never|no)\\b|n't", re.I)
CONTRAST = re.compile(r"\\b(but|however)\\b", re.I)

def length_cat(n):
    \"\"\"Hossz-kategória tokenszám alapján.\"\"\"
    return "rövid (<128)" if n < 128 else ("közepes (128-256)" if n <= 256 else "hosszú (>256, levágva)")

ea = pd.DataFrame({"text": list(test_ds["text"]), "label": y_test, "pred_logreg": pred_lr, "pred_distilbert": pred_bert, "tokens": test_lens})
ea["tagadás"] = ea["text"].str.contains(NEG); ea["ellentét"] = ea["text"].str.contains(CONTRAST)
ea["hossz"] = ea["tokens"].map(length_cat)
ea["err_logreg"] = ea["pred_logreg"] != ea["label"]; ea["err_distilbert"] = ea["pred_distilbert"] != ea["label"]

rows = [("összes", "-", ea)]
rows += [("tagadás", str(v), g) for v, g in ea.groupby("tagadás")]
rows += [("ellentét", str(v), g) for v, g in ea.groupby("ellentét")]
rows += [("hossz", v, g) for v, g in ea.groupby("hossz")]
err = pd.DataFrame([{"kategória": k, "érték": v, "n": len(g), "hibaarány_logreg": g["err_logreg"].mean(),
                     "hibaarány_distilbert": g["err_distilbert"].mean()} for k, v, g in rows])
err.to_csv(f"{RES}/error_rates.csv", index=False); print(err.round(4).to_string(index=False))

disagree = ea[ea["pred_logreg"] != ea["pred_distilbert"]]
print(f"A két modell {len(disagree)} esetben ({len(disagree)/len(ea):.1%}) tér el; ebből a DistilBERT {(disagree['err_logreg']).mean():.1%}-ban helyes.")

wrong = ea[ea["err_distilbert"]].sample(min(20, int(ea["err_distilbert"].sum())), random_state=CONFIG["seed"])
sample = wrong.assign(text=wrong["text"].str[:300], megjegyzes="")[["text", "label", "pred_distilbert", "pred_logreg", "tagadás", "ellentét", "hossz", "megjegyzes"]]
sample.to_csv(f"{RES}/errors_sample.csv", index=False)"""),

md("## 7. Összesítés és letöltés"),
code("""summary = pd.DataFrame(METRICS)
print(summary.round(4).to_string(index=False))
json.dump({"eda": eda, "best_logreg_params": str(best_lr_params), "hpo_best": study.best_params,
           "hpo_best_val_f1": study.best_value, "hpo_time_s": t_hpo, "n_disagree": int(len(disagree)),
           "smoke": SMOKE, "gpu": torch.cuda.get_device_name(0) if DEVICE_GPU else "cpu",
           "versions": {m.__name__: m.__version__ for m in [torch, transformers, datasets, sklearn, optuna]}},
          open(f"{RES}/summary.json", "w"), indent=1, ensure_ascii=False)

import shutil
shutil.make_archive("results", "zip", ".", RES)   # best_model is benne van; a GitHubra ne kerüljön fel
try:
    from google.colab import files; files.download("results.zip")
except ImportError:
    print("results.zip elkészült")"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                                "kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "main.ipynb")
print("main.ipynb written")
