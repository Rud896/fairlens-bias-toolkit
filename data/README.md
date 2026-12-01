# data/

Everything in this folder is downloaded or generated at runtime — no dataset is
committed to the repository.

```
data/
├── raw/            # cached source files (downloaded once)
│   ├── adult.data
│   ├── compas-scores-two-years.csv
│   └── german_credit.zip
└── embeddings/
    └── glove-wiki-gigaword-50.txt   # optional, 400k words × 50 dims (~171 MB)
```

## Sources

| Dataset | URL | Licence / notes |
|---|---|---|
| Adult Income | https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data | Public, UCI Machine Learning Repository |
| COMPAS | https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv | ProPublica analysis repository — academically controversial, see the in-app disclaimer |
| German Credit | https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip | Public, UCI Machine Learning Repository |
| GloVe subset | https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz | Public GloVe vectors (Stanford), 50-d |

All three tabular datasets are free for academic use.

## Offline use

After the first successful load the files in `raw/` are reused, so the app runs
without a network connection. For the NLP lab, put any word2vec-format text file
in `embeddings/` as `glove-wiki-gigaword-50.txt` and it will be used instead of a
download.

## Custom data

You can skip this folder entirely: the Dataset Explorer accepts a CSV upload.
The file needs a target column and at least one low-cardinality column that can
serve as a protected attribute.
