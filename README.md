# Claim-Based Retrieval in Patent Search: Reranking with Classification Information

Code and benchmark data (**EP-Claim1-XY**) for

> Y. Yılmaz, M. T. Üstündağ, "Claim-Based Retrieval in Patent Search: Reranking with Classification Information",
> *Bilişim Teknolojileri Dergisi* (International Journal of Informatics Technologies), 19 (100th Anniversary Special Issue), 35-49, 2026.
> [doi.org/10.17671/gazibtd.2092172](https://doi.org/10.17671/gazibtd.2092172)

Archived version of this repository: [doi.org/10.5281/zenodo.25781748](https://doi.org/10.5281/zenodo.25781748). For citations, please use the article.

(Turkish title: *Patent Araştırmasında İstem Temelli Erişim: Sınıflandırma Bilgisiyle Yeniden Sıralama*).

**Task.** Given the first claim of a European patent application, rank the documents cited as X or Y for claim 1 in the
EPO search report as high as possible.

**Benchmark.** 300 final evaluation queries from two subclass groups (F24B/C and F16K, 150 each) with 422
query-reference pairs, 744 training queries, fixed candidate pools and the top 40 candidates of the
[PaECTER](https://huggingface.co/mpi-inno-comp/paecter) patent embedding model (used unchanged) with nine
precomputed features. The final queries are disjoint from the training and earlier queries at the patent family level.

## Results

Final evaluation set, reranking the same 40 candidates (Tables 6 and 7 of the article):

| Method | F24B/C Recall@5 | F16K Recall@5 | Average | F24B/C MRR@10 | F16K MRR@10 |
|---|---|---|---|---|---|
| PaECTER (baseline) | 0.397 | 0.412 | 0.405 | 0.343 | 0.382 |
| **C** (untrained) | 0.414 | 0.490 | 0.452 | 0.369 | 0.429 |
| **M1** (nine features, linear) | 0.453 | 0.539 | 0.496 | 0.390 | 0.459 |

The two-sided 95% confidence interval of the M1 gain in F24B/C includes zero. The results describe reranking within
restricted candidate pools, not end-to-end retrieval from the full patent corpus; see Section 5.2 of the article.

**C** needs no training and can be added to any dense retriever when classification codes are available:

```
score(q, d) = z(cos(q, d)) + 0.5 * z(prox(q, d))
prox(q, d)  = ( Jaccard(full CPC codes) + Jaccard(CPC main groups) ) / 2
```

`cos` is the highest passage similarity of the document and `z` standardizes within the 40 candidates of the query.

**M1** is a nine-feature linear reranker (passage similarities, BM25, classification code proximity, baseline rank,
passage count) trained with a pairwise logistic loss on the 744 training applications.

## Quick start

After the installation below, evaluate a reranker of your own on the released candidates (CPU, no download):

```python
import numpy as np
from claimrerank import data
from claimrerank.evaluation import recall_at
from claimrerank.ranking import LinearRanker, baseline, score_c

m1 = LinearRanker(data.features("train"))
for name in ("final_f24", "final_f16k"):
    queries = data.features(name)          # query, docs (40 candidates), F (40 x 9 features), y (labels), n_relevant
    for label, score in (("PaECTER", baseline), ("C", score_c), ("M1", m1)):
        print(name, label, round(np.mean([recall_at(t["y"], score(t["F"]), t["n_relevant"]) for t in queries]), 3))
```

`score` is any function that maps the 40 x 9 feature matrix to 40 scores; the feature names are in
`claimrerank.retrieval.FEATURE_NAMES`.

## Repository layout

```
data/
  queries.csv            evaluation and training queries (EP application numbers, family, cutoff date, subclass)
  qrels.csv              relevance judgements: claim-1 X/Y citations, the document used, family-member substitution
  pools.csv              candidate pools (document numbers, publication date, family, how the document entered)
  classification.json    CPC codes (all publications) and IPC codes by publication kind, from EPO OPS
  features/*.jsonl.gz    the 40 baseline candidates per query with labels and the nine features
src/claimrerank/         library code (OPS client, parsing, passages, BM25, PaECTER encoder, features, models, statistics)
scripts/                 numbered steps; see below
results/                 outputs of the scripts as reported in the article
notebooks/reproduce_article.ipynb  recomputes the tables, Figure 2 and the main in-text results from data/ and compares
                                   them with the printed values (CPU, a few minutes); results that need the patent
                                   texts are compared from the stored outputs in results/
```

No patent text is redistributed. Texts are downloaded from EPO Open Patent Services (OPS) by `scripts/01_fetch.py`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Python 3.12 was used. A CUDA GPU is needed only for the embedding steps (02, 03, 05, 15).

## Reproducing the results

### From the released feature tables (no download, CPU only)

| Script | Article | Output |
|---|---|---|
| `06_cross_validation.py` | Table 5 | `results/cross_validation.json` |
| `07_final_evaluation.py` | Tables 6, 7; permutation test | `results/final_evaluation.json`, `results/permutation_test.json` |
| `08_ablation.py` | Table 8; pool diagnostics (Sec. 4.3) | `results/ablation.json` |
| `09_classification_source.py` | Table 9 | `results/classification_source.json` |
| `10_expanded_pools.py` | Table 10 | `results/expanded_pools.json` |
| `11_rank_changes.py` | Tables 11, 12 | `results/rank_changes.json` |
| `12_diagnostics.py` | Table 1; ROC-AUC and code sharing (Sec. 4.3) | `results/diagnostics.json` |
| `13_figure2.py` | Figure 2 | `results/figure2_recall5.png` |
| `14_text_statistics.py` | Table 2; feature correlations (Sec. 3.6); pool entry and publication years (Sec. 4.3) | `results/text_statistics.json` |
| `16_overlap_and_substitution.py` | without PaECTER focal patents (Sec. 4.2); directly cited and substituted references (Sec. 4.3) | `results/overlap_and_substitution.json` |

```bash
for s in 06 07 08 09 10 11 12 13 14 16; do python scripts/${s}_*.py; done
```

All random resampling uses fixed seeds, so the intervals in the article are reproduced exactly.

### From scratch

0. Optional: rebuild the query sets, relevance judgements and pools themselves (`data/queries.csv`, `qrels.csv`,
   `pools.csv`) from OPS search and bibliographic data:

   ```bash
   for s in 00a 00b 00c 00d 00e 00f 00g; do python scripts/${s}_*.py; done
   ```

   | Script | Builds |
   |---|---|
   | `00a_candidates.py` | candidate EP applications by IPC subclass and publication year, with their search report citations |
   | `00b_earlier_sets.py` | `earlier_f24` and the F16K development set (balanced X/Y sampling, seed 7) with their pools |
   | `00c_earlier_f16k.py` | `earlier_f16k` (seed 20261113) |
   | `00d_training.py` | `train` and `train_docs` |
   | `00e_final_sets.py` | `final_f24`, `final_f16k` (seed 20261114) |
   | `00f_expanded_pools.py` | `expanded_f24`, `expanded_f16k` |
   | `00g_export.py` | `work/build/{queries,qrels,pools}.csv` in the format of `data/` (the files in `data/` are not overwritten) |

   The procedure is in `src/claimrerank/build.py`. The lists were built in November 2026; from the OPS responses
   cached at that time the scripts reproduce the released CSV files byte for byte. Search results and bibliographic
   data served by OPS change over time, so a run against the live service can select other queries or documents;
   the released CSV files are the reference. With `CLAIMRERANK_OPS_OFFLINE=1` the OPS client answers only from the
   cache and never contacts the service.

1. `export OPS_KEY=... OPS_SECRET=...` (free registration at https://developers.epo.org), then
   `python scripts/01_fetch.py` – first claims and English descriptions (about 10,000 documents; responses are
   cached in `work/ops_cache`).
2. `python scripts/02_embed.py` – PaECTER passage embeddings for every pool (`work/emb`).
3. `python scripts/03_build_features.py` – baseline top 40 and features (`work/features`). To run steps 06–13 on
   the rebuilt tables, set `CLAIMRERANK_FEATURES=work/features`.
4. `python scripts/04_paecter_overlap.py` – queries that are focal patents in the PaECTER training data
   (downloads `mpi-inno-comp/paecter_dataset` from Hugging Face).
5. `python scripts/05_baseline_selection.py` – baseline selection on the earlier-stage evaluation set (Table 4).
6. `python scripts/15_earlier_stage_c.py` – the single measurement of C on the earlier-stage evaluation set (Sec. 4.1).
7. `python scripts/17_pools_without_final_references.py` – pools without the references added for the final queries
   (Sec. 4.4).
8. `python scripts/18_bm25_vocabulary.py` – BM25 with terms occurring in only one passage (Sec. 4.3).

Description texts and claims served by OPS can change over time (corrections, re-publications), and embeddings
computed with other hardware or library versions can differ in the last digits; rebuilt features may therefore
differ slightly from the released ones. The released feature tables are the ones used for the article.

## Data

* **Queries.** EP A1 applications published with a search report; the query is the English first claim. Sets:
  `train` (866 applications, 744 used: those with a relevant document among their top 40), `earlier_f24` /
  `earlier_f16k` (earlier-stage evaluation set used for baseline selection; 5 of the 64 `earlier_f24` queries have no
  reference document and are not used, leaving 59), `final_f24` / `final_f16k`
  (150 + 150 final evaluation queries, family-disjoint from all training, development and earlier queries).
* **Relevance.** Examiner citations of category X or Y whose claim range includes claim 1 (EPO OPS bibliographic
  data). A cited document that is not an EP or WO publication is replaced by an EP/WO member of its patent family
  with English full text (`substituted = 1`); for training, only directly cited EP/WO documents are used. Seven training
  citations are listed twice in the search report data and appear as duplicate rows.
  Documents published on or after the query's priority date (filing date if none) and documents of the query's own
  family are excluded per query.
* **Pools.** One pool per subclass group, shared by all queries of the group: the reference documents of the
  earlier and final queries plus EP documents of the same subclasses retrieved by IPC subclass and publication year.
  `entry` marks documents added as references of final queries (`final_reference`) and the label-independent
  documents of the enlarged pools (`expansion`). The training pool is `train_docs + earlier_f24 + earlier_f16k_dev`.
  Results therefore describe reranking within these pools, not end-to-end retrieval from the full patent corpus.
* **Classification codes** were retrieved from OPS in November 2026 and may differ from those available when the
  search reports were drawn up.

## Licences

* Code: MIT (see `LICENSE`).
* Benchmark in `data/` (selection of queries, relevance judgements, pools, feature tables): CC BY 4.0. This licence
  covers the authors' contribution. The underlying bibliographic data (publication numbers and dates, citations,
  families, CPC and IPC codes) come from the EPO's Open Patent Services, are included as part of this benchmark and
  remain subject to the [OPS terms and conditions](https://www.epo.org/en/service-support/ordering/ops-terms-and-conditions);
  they may not be redistributed on their own. Source: European Patent Office (EPO), OPS, November 2026.
* PaECTER (`mpi-inno-comp/paecter`) and its training dataset are distributed by their authors under their own licences.

## Citation

If you use the code, the benchmark or the feature tables, please cite the article:

```bibtex
@article{yilmaz2026claim,
  author  = {Y{\i}lmaz, Yavuz and {\"U}st{\"u}nda{\u{g}}, Mutlu Tahsin},
  title   = {Claim-Based Retrieval in Patent Search: Reranking with Classification Information},
  journal = {Bili{\c{s}}im Teknolojileri Dergisi},
  volume  = {19},
  number  = {100. Y{\i}l {\"O}zel Say{\i}s{\i}},
  pages   = {35--49},
  year    = {2026},
  doi     = {10.17671/gazibtd.2092172}
}
```
