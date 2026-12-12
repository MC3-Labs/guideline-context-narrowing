# Cardiology guideline corpus

These `seed_*.md` files are **paraphrased, generic summaries** of widely-cited
cardiology guideline content (AHA / ACC / ESC), included so that the retrieval
pipeline can be smoke-tested end-to-end without requiring redistribution of
any copyrighted source. They are **not** a substitute for the actual
guidelines and must not be used for clinical decision-making.

For the real pilot, drop full guideline text (e.g. converted from PDF with
`pdftotext`) into this directory with a YAML header:

    ---
    source: 2023 ACC/AHA/ACCP/HRS Guideline for the Diagnosis and Management of AFib
    year: 2023
    topic_tags: [afib, anticoagulation]
    ---
    <body text...>

Then rebuild the index:

    python scripts/build_corpus.py --in data/guidelines/cardiology \
        --out data/processed/cardiology_passages.jsonl
    python scripts/build_index.py --corpus data/processed/cardiology_passages.jsonl \
        --out data/processed/cardiology.bm25.pkl
