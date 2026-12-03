# Curated interaction support at N=35

We used the published human CollecTRI regulons, Zenodo version 2.0.
The downloaded file matched the publisher's MD5. The analysis receipt
records its SHA-256, the frozen GENCODE v23 mapping checksum and the
mapping and null rules. We mapped exact, unambiguous human gene symbols
to study Ensembl identifiers and deduplicated directed pairs. The score
ignores interaction sign. Unannotated pairs remain unlabeled.
[CollecTRI release](https://zenodo.org/records/8192729) ·
[Resource paper](https://doi.org/10.1093/nar/gkad841)

| Tissue | Mapped TFs | Mapped targets | Evaluable pairs | Curated pairs | Matched K |
|---|---:|---:|---:|---:|---:|
| BRCA | 913/915 | 1,917/1,983 | 1,750,221 | 4,660 | 6,274 |
| LUAD | 627/628 | 1,857/1,912 | 1,164,339 | 4,224 | 4,010 |

K equals the mapped prior support count at 1e-6. Each method is evaluated
on the same tissue-specific universe at the same K. Fractional cutoff ties
are used for curated overlap. The degree-aware null uses a concrete
shortlist selected with seed 5099 if ties span the cutoff. Each distinct
shortlist was compared with 200 independently seeded bipartite
double-edge-swap chains, using seeds 5101–5300 and 20 proposals per
edge per chain. Each rewire preserved all TF and target degrees exactly.
The minimum proposal acceptance was 87.6%. Identical shortlists share
their null draws. There were 13 distinct shortlists across the 32 method-draw
records.

| Tissue | Method | Median curated hits | Median support fraction | Median enrichment | Draws above null 95th percentile |
|---|---|---:|---:|---:|---:|
| BRCA | Prior | 64 | 1.020% | 1.76× | 4/4 |
| BRCA | Four-bootstrap NetREX | 65.5 | 1.044% | 1.97× | 4/4 |
| BRCA | Frozen ungated | 64 | 1.020% | 1.76× | 4/4 |
| BRCA | Intercept candidate | 64 | 1.020% | 1.76× | 4/4 |
| LUAD | Prior | 61 | 1.521% | 3.15× | 4/4 |
| LUAD | Four-bootstrap NetREX | 61 | 1.521% | 3.69× | 4/4 |
| LUAD | Frozen ungated | 61 | 1.521% | 3.15× | 4/4 |
| LUAD | Intercept candidate | 61 | 1.521% | 3.15× | 4/4 |

All four methods met the plausibility rule in both tissues. The repeated
prior rows represent one fixed shortlist per tissue. The intercept
shortlist is identical to the prior on all eight draws. Its shortlist
agrees with the frozen adapter on five draws and differs by one replacement
edge on each of the other three. Curated support counts are identical for
the prior and both adapters on all eight draws. Against four-bootstrap
NetREX, median paired support-fraction differences for each adapter were
−0.00024 in breast and 0.00000 in lung. The largest absolute difference
on any draw was 0.00125. Both comparisons are within the 0.005 practical
margin. The curated resource supports regulatory-interaction plausibility
but cannot distinguish reweighting of an identical shortlist. It does not
test tumor-specific rewiring.

The mapped universe, per-draw fractional and concrete overlap, shortlist
hashes, exact rewire outcomes and paired contrasts are recorded in
`outputs/final_curated_support_v1/`. The per-draw and null files contain
the observed hit counts, null means and 95th percentiles, accepted swap counts
and fixed seeds. No additional resources or budgets were evaluated.
