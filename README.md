# Véleményelemzés az IMDB adathalmazon: TF-IDF baseline vs. finomhangolt DistilBERT

Angol nyelvű filmkritikák pozitív/negatív osztályozása. Két hagyományos módszert (TF-IDF + logisztikus regresszió, TF-IDF + Multinomial Naive Bayes) hasonlítunk össze egy finomhangolt DistilBERT modellel. A projekt része az Optuna-alapú hiperparaméter-optimalizálás, a `max_length` abláció, a kevés adatos tanulási görbe és a hibaelemzés.

## Futtatás Colabban 3 lépésben

1. Nyisd meg a `main.ipynb`-t a [Google Colabban](https://colab.research.google.com) (Fájl → Notebook feltöltése).
2. Futtatókörnyezet → Futtatókörnyezet típusának módosítása → **T4 GPU**.
3. Futtatókörnyezet → **Összes futtatása**. Kb. 40 perc; a végén a `results.zip` letöltődik (metrikák, ábrák, legjobb modell).

Helyi kódellenőrzés GPU nélkül: `SMOKE=1` környezeti változóval a notebook apró részhalmazon fut.

## Eredmények

Lásd: `results/metrics.csv` és `docs/dokumentacio.md`.

## Mappaszerkezet

```
main.ipynb            teljes pipeline (adat → baseline → DistilBERT → HPO → abláció → tanulási görbe → hibaelemzés)
build_notebook.py     a main.ipynb forrása (a cellák itt szerkeszthetők)
results/              metrics.csv, hpo_trials.csv, learning_curve.csv, error_rates.csv, errors_sample.csv, figures/
docs/                 dokumentacio.md, prezentacio.pptx
```

Reprodukálhatóság: minden véletlenszerűség seed=42; a test halmazt csak a végső kiértékeléshez használjuk, a modellválasztás és a HPO a validációs halmazon történik.
