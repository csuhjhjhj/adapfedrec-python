Place dataset rating files here before running experiments.

Expected layout:

```text
data/
  ml-100k/ratings.dat
  ml-1m/ratings.dat
  lastfm-2k/ratings.dat
```

The raw datasets are not redistributed in this repository. Please download
MovieLens-100K, MovieLens-1M, and LastFM-2K from their official sources or from
the dataset source used in your experimental protocol, then convert them to the
four-column `uid,mid,rating,timestamp` format expected by `train.py`.
