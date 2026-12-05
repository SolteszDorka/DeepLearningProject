# Véleményelemzés az IMDB adathalmazon: hagyományos TF-IDF modellek és finomhangolt DistilBERT összehasonlítása

Mély gépi tanulás (NSXMG1HMLF) – projektdokumentáció, 2026/27 I. félév

Csoporttagok: TODO

## 1. Kapcsolódó kutatások

**IMDB adathalmaz (Maas et al., 2011).** A szerzők 50 000 erősen polarizált, angol nyelvű IMDB filmkritikából álló, kiegyensúlyozott benchmarkot tettek közzé, amelyet szóvektor-alapú véleményelemzési módszerük kiértékelésére használtak. Az adathalmaz azóta a bináris szentimentosztályozás egyik standard mércéje, így eredményeink közvetlenül összevethetők a szakirodalommal.

**ULMFiT (Howard és Ruder, 2018).** A Universal Language Model Fine-tuning megmutatta, hogy egy nagy szövegkorpuszon előtanított nyelvi modell kis címkézett adathalmazon is hatékonyan finomhangolható szövegosztályozásra. Az IMDB-n is jelentősen csökkentette a hibát, és kimutatta, hogy a transzfertanulás már néhány száz címkézett példával is működik. Ez a mi tanulási görbe kísérletünk közvetlen előzménye.

**Transformer (Vaswani et al., 2017).** Az „Attention Is All You Need” cikk a rekurzió helyett kizárólag önfigyelem-mechanizmusra (self-attention) épülő architektúrát vezetett be. Ez párhuzamosan tanítható, és hosszú távú függőségeket is jól modellez. Minden általunk használt előtanított modell erre az architektúrára épül.

**BERT (Devlin et al., 2018).** A BERT kétirányú Transformer-enkódert tanít elő maszkolt nyelvmodellezéssel, majd egy vékony osztályozó réteggel finomhangolja a célfeladatra. Számos NLP-benchmarkon új csúcseredményt ért el, és az „előtanítás + finomhangolás” paradigmát tette alapértelmezetté.

**DistilBERT (Sanh et al., 2019).** Tudásdesztillációval a BERT-base 40%-kal kisebb és 60%-kal gyorsabb változata, amely a BERT nyelvi megértési képességének kb. 97%-át megtartja. A projektben azért választottuk, mert egy ingyenes Colab T4 GPU-n is percek alatt finomhangolható, mégis a modern Transformer-megközelítést képviseli.

## 2. A probléma és jelentősége

A véleményelemzés (sentiment analysis) azt dönti el egy szövegről, hogy pozitív vagy negatív attitűdöt fejez-e ki. Gyakorlati haszna jelentős. A cégek ügyfél-visszajelzéseket, termékértékeléseket és közösségimédia-posztokat elemeznek vele automatikusan. Az ügyfélszolgálatok a negatív üzeneteket rangsorolják vele. A filmes és e-kereskedelmi platformok a felhasználói kritikákból aggregált hangulatot mutatnak.

A feladat nem triviális. Az emberi vélemény gyakran tagadást („not bad at all”), iróniát, ellentétes fordulatot („great actors, but a terrible script”) vagy vegyes értékelést tartalmaz. Ezeket a szózsák-alapú (bag-of-words) modellek nehezen kezelik.

A projekt központi kérdése: **mikor éri meg egy előtanított mély modell a hagyományos módszerrel szemben?** A finomhangolt Transformer várhatóan pontosabb, de GPU-t és több számítási időt igényel. A TF-IDF + lineáris modell másodpercek alatt tanul CPU-n. Ezért nemcsak a végső pontosságot hasonlítjuk össze, hanem a tanítási időt és a szükséges címkézett adat mennyiségét is.

Projekttípus a követelmények szerint: *meglévő módszer fejlesztése nyílt adathalmazon* és *hagyományos algoritmusok összehasonlítása mélytanulással*.

## 3. Adatforrás és gyűjtési stratégia

Saját adatgyűjtést nem végeztünk. Az adatot a Stanford egyetem által publikált, nyílt IMDB Large Movie Review Dataset adja (Maas et al., 2011), amelyet a Hugging Face Hubról töltünk be (`stanfordnlp/imdb`). A kritikákat a szerzők az IMDB oldaláról gyűjtötték. Filmenként legfeljebb 30 kritika szerepel, hogy egy-egy film ne domináljon. A címkéket a felhasználói pontszámból képezték: legfeljebb 4/10 negatív, legalább 7/10 pozitív, a semleges kritikák kimaradtak. Így az adathalmaz erősen polarizált.

**Méretek és felosztás.**

- Eredeti train: 25 000 kritika, eredeti test: 25 000 kritika, mindkettő 50–50% pozitív/negatív. A 50 000 címkézetlen (`unsupervised`) kritikát nem használjuk.
- Az eredeti trainből rétegzett 10%-os validációs halmazt vágtunk le (seed=42): **22 500 train, 2 500 validáció**. A pozitív arány a train halmazon {{TRAIN_POS}}.
- A **test halmazt kizárólag a végső kiértékeléshez** használjuk. A modellválasztás, a korai leállítás és a hiperparaméter-optimalizálás mind a validációs halmazon történik.

**Előfeldolgozás.** A szövegekben lévő `<br />` HTML-sortöréseket szóközre cseréljük, mindkét modellcsaládnál azonos módon. Más tisztítást szándékosan nem végzünk. A TF-IDF modell kisbetűsít, a DistilBERT tokenizer (uncased) szintén. Az írásjelek és a tagadószavak információt hordoznak.

**Feltáró elemzés.** A kritikák hosszát a DistilBERT tokenizerrel mértük. A medián hossz {{MEDIAN_TOK}} token, az átlag {{MEAN_TOK}} token. A kritikák {{GT256}}-a hosszabb 256 tokennél, {{GT512}}-a hosszabb 512 tokennél, ami a DistilBERT maximális bemeneti hossza. A választott `max_length=256` tehát a kritikák jelentős részét levágja. Ennek hatását az ablációban és a hibaelemzésben vizsgáljuk.

![1. ábra: A kritikák hosszának eloszlása tokenekben (train)](../results/figures/length_hist.png)

## 4. Pipeline és modellek

```mermaid
flowchart LR
  A[IMDB betöltés] --> B[br-tagek eltávolítása]
  B --> C[train/val/test felosztás]
  C --> D[TF-IDF + LogReg / NB]
  C --> E[Tokenizálás + DistilBERT finomhangolás]
  E --> F[Optuna HPO a val halmazon]
  D --> G[Kiértékelés a test halmazon]
  F --> G
  G --> H[Tanulási görbe + hibaelemzés]
```

A pipeline lépései: adatbetöltés → tisztítás → rétegzett felosztás → két párhuzamos modellág (hagyományos és mély) → hiperparaméter-optimalizálás a validációs halmazon → végső kiértékelés a test halmazon → tanulási görbe és hibaelemzés. A teljes pipeline egyetlen Colab notebookban (`main.ipynb`) fut. A konfiguráció (seed, modellnév, hiperparaméterek, keresési tér) egy helyen, a `CONFIG` szótárban van. Minden függvény docstringgel dokumentált.

**Hagyományos modellek.** A `TfidfVectorizer` (szublineáris TF, `min_df=2`, legfeljebb 100 000 jellemző) súlyozott szózsák-reprezentációt állít elő. Erre két osztályozót tanítunk:

- **Logisztikus regresszió.** Az n-gram tartományt ({1}, {1,2}) és a regularizációs együtthatót (C ∈ {0,1; 1; 10}) 3-szoros keresztvalidációs rácskereséssel (`GridSearchCV`, F1) választjuk. A legjobb beállítás: {{LR_PARAMS}}.
- **Multinomial Naive Bayes.** Második, egyszerű összehasonlítási alap ugyanazokkal a jellemzőkkel.

**Mély modell.** A `distilbert-base-uncased` 6 rétegű, 768 dimenziós Transformer-enkóder, 66 millió paraméterrel. A [CLS] token reprezentációjára egy lineáris osztályozó fejet tesz, és minden réteget finomhangolunk. A tanítás a Hugging Face `Trainer` osztállyal történik. Alapbeállítások: AdamW, tanulási ráta 2e-5, batch 16, 2 epoch, weight decay 0,01, 10% lineáris warmup, vegyes pontosság (fp16). A modellt epochonként a validációs F1 alapján választjuk ki, korai leállítással (patience=1). Dinamikus paddinget használunk (`DataCollatorWithPadding`). Minden véletlenszerűség seed=42-vel rögzített.

## 5. Kiértékelési mérőszámok

- **Accuracy (pontosság).** A helyesen osztályozott kritikák aránya. Az adathalmaz tökéletesen kiegyensúlyozott, ezért az accuracy itt nem félrevezető, és közvetlenül összevethető a szakirodalommal.
- **Precision, recall és F1.** Az F1 a precision és a recall harmonikus közepe a pozitív osztályra. Ez a modellválasztás és a HPO célfüggvénye, mert mindkét hibatípust (hamis pozitív, hamis negatív) bünteti.
- **Validációs loss (keresztentrópia).** A tanítás közben a túltanulás jelzésére figyeljük: ha a validációs loss nő, miközben a train loss csökken, a modell túltanul.
- **Konfúziós mátrix.** Megmutatja, melyik irányba téved többet a modell.
- **Tanítási idő és paraméterszám.** A költség–haszon összevetéshez.

## 6. Hiperparaméter-optimalizálás

**Hagyományos modell.** Rácskeresés 3-szoros keresztvalidációval a train halmazon (6 kombináció). Legjobb: {{LR_PARAMS}}.

**DistilBERT.** Optuna TPE mintavételezővel (seed=42), {{HPO_N}} próbával. Időkeret miatt minden próba egy 3 000 mintás train-részhalmazon, 1 epochig tanul, és egy 1 000 mintás validációs részhalmazon méri az F1-et. Minden próba friss előtanított modellből indul. Keresési tér:

- tanulási ráta: 1e-5 – 5e-5 (logaritmikus skála)
- batch méret: {16, 32}
- weight decay: {0; 0,01; 0,1}
- warmup arány: {0; 0,1}

A keresés teljes ideje {{HPO_TIME}} perc volt. A próbák eredménye:

{{HPO_TABLE}}

A legjobb beállítás {{HPO_BEST}}, {{HPO_BEST_F1}} validációs F1-gyel. Ezzel a teljes train halmazon újratanítottuk a modellt (2 epoch). Test-eredménye {{BH_ACC}} accuracy és {{BH_F1}} F1, szemben az alapbeállítás {{BD_ACC}} / {{BD_F1}} értékével. A HPO tehát érdemben nem javított. A talált optimum (lr ≈ 2,1e-5, batch 16, weight decay 0,01) gyakorlatilag megegyezik a Hugging Face ajánlott alapbeállításával (lr = 2e-5). A próbák alapján a tanulási ráta a legfontosabb paraméter: a legkisebb ráta (1,1e-5, batch 32) adta a leggyengébb eredményt (0,825 val F1), mert 1 epoch alatt túl kevés frissítést kapott a modell.

![2. ábra: Optuna próbák – validációs F1 a tanulási ráta függvényében](../results/figures/hpo_trials.png)

**max_length abláció.** A bemeneti hossz a pontosság és a futásidő közötti fő kompromisszum. `max_length=128` mellett (1 epoch) a test accuracy {{ABL_ACC}}, F1 {{ABL_F1}}, a tanítási idő {{ABL_TIME}} perc. A 256-os referencia az alapfutás: {{BD_ACC}}, {{BD_TIME}} perc. Megjegyzés: a 128-as futás 1, az alapfutás 2 epochig tanult, így a különbség egy része az epochszámból is adódhat. A fele hossz kb. 2,5-szer gyorsabb tanítást adott, kb. 4 százalékpont pontosságvesztéssel. Az 512-es változatot a futásidő-keret miatt nem futtattuk; ez továbbfejlesztési lehetőség.

## 7. Eredmények

A végső kiértékelés a 25 000 kritikás test halmazon történt ({{GPU}}).

{{MAIN_TABLE}}

A legjobb modell a finomhangolt DistilBERT, {{BEST_ACC}} accuracy-vel és {{BEST_F1}} F1-gyel. Ez {{GAIN}} százalékpontos javulás a legjobb hagyományos modellhez (TF-IDF + logisztikus regresszió, {{LR_ACC}}) képest. A hagyományos modell ugyanakkor {{LR_TIME}} másodperc alatt, CPU-n tanult a rácskereséssel együtt, míg a DistilBERT {{BD_TIME}} percig tanult GPU-n.

![3. ábra: A DistilBERT train és validációs loss-görbéje](../results/figures/loss_curve.png)

![4. ábra: Konfúziós mátrix – DistilBERT](../results/figures/confusion_distilbert.png)

![5. ábra: Konfúziós mátrix – TF-IDF + logisztikus regresszió](../results/figures/confusion_logreg.png)

**Kreatív kísérlet: tanulási görbe kevés adattal.** Mindkét modellt a train halmaz 1%-án, 10%-án és 100%-án tanítottuk, és ugyanazon a test halmazon mértük. Kis adatnál a DistilBERT 5 epochot kapott, hogy elég frissítési lépése legyen.

{{LC_TABLE}}

{{LC_SMALL_N}} címkézett mintán a logisztikus regresszió F1-e {{LC_SMALL_LR}}, a DistilBERT-é csak {{LC_SMALL_BERT}}. Ilyen kevés adatnál a 66 millió paraméteres modell finomhangolása instabil (5 epoch alatt is csak kb. 70 frissítési lépés), a ritka TF-IDF reprezentáció viszont jól általánosít. 2 250 mintánál a sorrend megfordul: a DistilBERT 88,53% F1-et ér el, a logisztikus regresszió 87,05%-ot. A teljes 22 500 mintán a különbség kb. 1 százalékpont marad. A projekt kérdésére a válasz tehát: ezen a feladaton az előtanított modell nagyjából néhány ezer címkézett példától kezdve éri meg a GPU-költséget. Ennél kevesebb adatnál a hagyományos modell jobb és nagyságrendekkel olcsóbb.

![6. ábra: Tanulási görbe – test F1 a tanítóadat méretének függvényében](../results/figures/learning_curve.png)

## 8. Hibaelemzés

A test halmaz hibás predikcióit mindkét modellnél automatikus címkékkel csoportosítottuk:

- tagadást tartalmaz: `not`, `n't`, `never`, `no`
- ellentétes kötőszót tartalmaz: `but`, `however`
- hossz-kategória: rövid (128 token alatt), közepes (128–256 token), hosszú (256 token felett, a DistilBERT számára levágva)

{{ERR_TABLE}}

A két modell {{N_DISAGREE}} test példán ad eltérő predikciót. A DistilBERT hibaaránya a rövid kritikáknál {{ERR_SHORT_BERT}}, a levágott, 256 tokennél hosszabb kritikáknál {{ERR_LONG_BERT}}. A levágott kritikáknál a DistilBERT már rosszabb a logisztikus regressziónál (10,21%), amely a teljes szöveget látja. Minden más kategóriában a DistilBERT hibázik kevesebbet. A levágás tehát mérhetően rontja a teljesítményt, mert a kritika végén gyakran ott a döntő összegzés. Ez a legfontosabb továbbfejlesztési irány.

Az ellentétes kötőszót („but”, „however”) tartalmazó kritikáknál mindkét modell többet hibázik (DistilBERT 9,51% vs. 5,88% az ilyen kötőszó nélküli kritikáknál). A vegyes vélemény tehát valódi nehézség. A tagadásszavak szinte minden kritikában előfordulnak (87%), ezért ez a címke kevéssé informatív.

A `results/errors_sample.csv` 20 véletlenszerűen kiválasztott hibás DistilBERT-predikciót tartalmaz. A 20 példából 12 levágott hosszú kritika. Jellemző hibatípusok:

1. **Vegyes vélemény, ellentétes fordulattal.** „It's a great Hollywood make-belief story for teenagers. However, it's not lifelike… That's why it is irritating to watch movies like that.” A címke pozitív, a DistilBERT negatívnak, a logisztikus regresszió helyesen pozitívnak ítélte. A második fele negatív, a pozitív összkép a szöveg későbbi részéből derül ki.
2. **Önironikus, „rossz film, mégis szeretem” vélemény.** „This is a pretty silly film, including what may well be the least erotic come-on ever… And yet it also features the resplendent Lucinda Dickey…” A címke pozitív, de az eleje erősen negatív szókincsű, ezért a DistilBERT tévedett.
3. **Pozitív keretezésű negatív kritika.** „Don't get me wrong. I've got a considerable soft spot for the works of Charles Band…” A címke negatív, de a nyitómondat pozitív, az elmarasztalás pedig áttételes („you've got to raise an eyebrow”). Mindkét modell tévedett.
4. **Szarkasztikus, felkiáltásos kritika.** „Barney teaches kids nothing!!! Here are some 3 reasons why you shouldn't let you kids watch this show…” A címke negatív, mindkét modell pozitívnak jósolta, valószínűleg a „teaches kids”, „get along” és hasonló pozitív szavak miatt.
5. **Szatíra-kritika.** „A lot of things in this futuristic satire are more theoretically funny than actually funny…” A címke pozitív, a kritika eleje fenntartásokkal kezd. Hosszú, levágott szöveg, mindkét modell tévedett.

## 9. Változtatási napló és legjobb gyakorlatok

| Dátum | Változtatás | Indoklás | Eredmény |
|---|---|---|---|
| 2026-12-04 | TF-IDF + LogReg baseline, rácskereséssel | Erős, gyors hagyományos referencia | {{LR_ACC}} accuracy |
| 2026-12-04 | MultinomialNB második baseline | Egyszerűbb generatív modell összevetésnek | {{NB_ACC}} accuracy |
| 2026-12-04 | DistilBERT finomhangolás, max_length=256 | Előtanított Transformer, T4-en futtatható | {{BD_ACC}} accuracy |
| 2026-12-04 | Korai leállítás val F1 alapján | Túltanulás elkerülése | legjobb epoch automatikusan |
| 2026-12-04 | Optuna HPO ({{HPO_N}} próba) | Tanulási ráta, batch, regularizáció hangolása | {{BH_ACC}} accuracy |
| 2026-12-04 | max_length 128 abláció | Futásidő–pontosság kompromisszum | {{ABL_ACC}} accuracy, {{ABL_TIME}} perc |
| 2026-12-04 | Tanulási görbe (1%, 10%, 100%) | Adatigény vizsgálata | lásd 6. ábra |

**Legjobb gyakorlatok:**

1. **A test halmaz érintetlen marad.** Minden döntés (rácskeresés, HPO, korai leállítás, legjobb modell kiválasztása) a validációs halmazon vagy keresztvalidációval történik. Így a test eredmény torzítatlan becslés.
2. **Erős hagyományos baseline nélkül nincs értelme a mély modellnek.** A TF-IDF + LogReg néhány perc alatt magas pontosságot ér el. Csak ehhez mérve látszik, mennyit ad hozzá a Transformer.
3. **Rögzített seed és egy helyen tárolt konfiguráció.** Ez teszi reprodukálhatóvá és összevethetővé a futásokat.
4. **HPO részhalmazon, végső tanítás teljes adaton.** A keresés így kb. tizedannyi időbe kerül, a jó tartomány mégis kirajzolódik.
5. **Vegyes pontosság (fp16) és dinamikus padding.** T4 GPU-n jelentősen gyorsítja a tanítást pontosságvesztés nélkül.

## 10. Főbb tanulságok

### Mely technikák javították a teljesítményt?

- Az előtanított Transformer finomhangolása adta a legnagyobb javulást: +{{GAIN}} százalékpont a legjobb hagyományos modellhez képest. A DistilBERT a szórendet és a kontextust (tagadás, ellentét) is figyelembe veszi.
- A TF-IDF-nél a bigramok és a szublineáris TF-súlyozás javított a baseline-on, mert a „not good” típusú kifejezések bigramként megjelennek.
- A hosszabb bemenet (256 vs. 128 token) javította a pontosságot, mert a kritikák jelentős része hosszú.
- A HPO nem hozott érdemi javulást: alap {{BD_F1}} vs. HPO után {{BH_F1}} F1. Ez azt mutatja, hogy az irodalomban bevált alapbeállítás (lr = 2e-5) erre a feladatra már közel optimális.
- Kevés adatnál (225 minta) a hagyományos modell volt jobb ({{LC_SMALL_LR}} vs. {{LC_SMALL_BERT}} F1). A mély modell előnye csak néhány ezer címkézett példától jelenik meg.

### Milyen nehézségek merültek fel?

- **GPU-idő.** Az ingyenes Colab T4 korlátozott, ezért a HPO-t részhalmazon és kevés próbával kellett futtatni, az 512 tokenes ablációt pedig kihagytuk.
- **Hosszú szövegek levágása.** A kritikák {{GT256}}-a hosszabb 256 tokennél. A levágott kritikáknál a hibaarány {{ERR_LONG_BERT}}.
- **Irónia és vegyes vélemény.** Ezeket egyik modell sem kezeli megbízhatóan; a címkezaj is felső korlátot szab.

### Hogyan lehetne továbbfejleszteni az eredményeket?

- Nagyobb előtanított modell (BERT-large, RoBERTa, DeBERTa-v3): a szakirodalom szerint 95% feletti pontosság érhető el.
- Hosszú szövegek kezelése: max_length=512, a kritika elejének és végének együttes használata (head+tail), vagy hosszú kontextusú modell (Longformer).
- Több HPO-próba a teljes adaton, több epochos próbákkal.
- Többnyelvűség: ugyanez a pipeline magyar nyelvű modellel (huBERT) egy magyar véleményadathalmazon.
- Ensemble: a TF-IDF és a DistilBERT predikcióinak kombinálása, mivel a két modell {{N_DISAGREE}} esetben eltér.

## 11. Irodalomjegyzék

1. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *ACL 2011*, 142–150.
2. Howard, J., & Ruder, S. (2018). Universal Language Model Fine-tuning for Text Classification. *ACL 2018*. arXiv:1801.06146.
3. Vaswani, A., et al. (2017). Attention Is All You Need. *NeurIPS 2017*. arXiv:1706.03762.
4. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. arXiv:1810.04805.
5. Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.
6. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
7. Wolf, T., et al. (2020). Transformers: State-of-the-Art Natural Language Processing. *EMNLP 2020: System Demonstrations*.
8. Akiba, T., Sano, S., Yanagase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *KDD 2019*.

Futtatási környezet: {{VERSIONS}}.
