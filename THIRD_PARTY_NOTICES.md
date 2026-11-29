# Third-party data

`data/system_prompt.txt` contains 18 annotated training requests of the MASSIVE dataset 1.1; `data/sample.json` and
`data/replication_manifest.json` identify benchmark requests; the files in `results/` store model replies, which can
repeat wording of the requests. MASSIVE (https://github.com/alexa/massive), © Amazon.com, Inc., is licensed under CC
BY 4.0 (https://creativecommons.org/licenses/by/4.0/). According to its NOTICE file, the English portion of MASSIVE is
derived from SLURP (https://github.com/pswietojanski/slurp; E. Bastianelli et al., "SLURP: A Spoken Language
Understanding Resource Package", EMNLP 2020, https://doi.org/10.18653/v1/2020.emnlp-main.588), also under CC BY 4.0.
The MIT licence of this repository covers the code only.

`data/replication_manifest.json` also identifies requests, and the replies in `results/replication/` can repeat
wording, of the SNIPS benchmark of June 2017 by Snips (https://github.com/sonos/nlu-benchmark), released under CC0 1.0
(https://creativecommons.org/publicdomain/zero/1.0/) with a request to cite A. Coucke et al., "Snips Voice Platform:
an embedded Spoken Language Understanding system for private-by-design voice interfaces", 2018
(https://arxiv.org/abs/1805.10190). The SNIPS requests are taken from the tagged train/valid/test split distributed
with C.-W. Goo et al., "Slot-Gated Modeling for Joint Slot Filling and Intent Prediction", NAACL 2018
(https://github.com/MiuLab/SlotGated-SLU), which states no licence of its own; that split is downloaded at a pinned
commit and not redistributed here.
