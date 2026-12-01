"""
6_NLP_Bias_Lab.py
-----------------
Optional NLP extension: gender associations in pretrained GloVe word vectors,
WEAT-style effect sizes, and a hard-debiasing demonstration.

Nothing on this page can break the core workflow: every embedding operation is
guarded, and the module simply reports that it is unavailable if the vectors
cannot be loaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import math

import pandas as pd
import streamlit as st

from src import ui
from src import visualizations as viz
from src import nlp_bias

ui.setup_page("NLP Bias Lab", "🧠")
ui.page_header(
    "NLP Bias Lab",
    "Word embeddings learn the associations of the text they were trained on. This lab "
    "measures how strongly occupation words lean male or female in GloVe, then removes "
    "the gender direction and measures again.",
    eyebrow="Optional extension · Step 6 of 7",
)

ui.callout(
    "<b>Optional module.</b> The core tabular workflow works without this page. If the "
    "vectors cannot be loaded, everything else keeps running.",
)

st.markdown("## How the measurement works")
c1, c2, c3 = st.columns(3, gap="large")
with c1:
    ui.card("Target words", "Career words (executive, salary, engineer…) and family words "
                            "(home, children, wedding…).")
with c2:
    ui.card("Attribute words", f"{len(nlp_bias.MALE_WORDS)} male terms and "
                               f"{len(nlp_bias.FEMALE_WORDS)} female terms, e.g. he/she, "
                               "man/woman, father/mother.")
with c3:
    ui.card("Effect size", "d = mean(s) / std(s) where s(w) = mean cos(w, male) − "
                           "mean cos(w, female). d ≈ 0 means no association.")

with st.expander("The exact WEAT statistic used here"):
    st.markdown(
        """
For a target word *w* and attribute sets *A* (male) and *B* (female):

```
s(w, A, B) = mean_{a∈A} cos(w, a) − mean_{b∈B} cos(w, b)
d          = mean_w s(w, A, B) / std_w s(w, A, B)
```

Positive `s` means the word sits closer to the male terms. This is the WEAT
effect-size construction of Caliskan, Bryson & Narayanan (2017); the per-word
scores are a plain cosine approximation, which we label as such.
        """
    )

# --------------------------------------------------------------------------- #
# Load embeddings
# --------------------------------------------------------------------------- #
st.markdown("## Load the embeddings")
ready = nlp_bias.embeddings_ready()
embeddings = st.session_state.get("embeddings")

if embeddings is None:
    if ready:
        if st.button("Load cached GloVe vectors", type="primary"):
            with st.spinner("Reading word vectors …"):
                try:
                    st.session_state["embeddings"] = nlp_bias.load_embeddings(allow_download=False)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not load the vectors: {exc}")
    else:
        st.caption(
            "No local embedding file found. The first run downloads a 66 MB GloVe subset "
            "(`glove-wiki-gigaword-50`, 400k words, 50 dimensions) into "
            "`data/embeddings/`. After that it works offline."
        )
        if st.button("Download and load GloVe vectors (66 MB)", type="primary"):
            with st.spinner("Downloading and parsing word vectors — this takes a moment …"):
                try:
                    st.session_state["embeddings"] = nlp_bias.load_embeddings(allow_download=True)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Embeddings are unavailable: {exc}")
                    st.info(
                        "Without internet access you can place any GloVe-format text file "
                        "(one 'word v1 v2 … v50' per line) in `data/embeddings/` as "
                        "`glove-wiki-gigaword-50.txt`."
                    )
    ui.footer()
    st.stop()

emb = embeddings
ui.tiles([
    {"label": "Vocabulary", "value": f"{len(emb):,}"},
    {"label": "Dimensions", "value": emb.dim},
    {"label": "Source", "value": "GloVe", "note": emb.name},
])

# --------------------------------------------------------------------------- #
# Association analysis
# --------------------------------------------------------------------------- #
st.markdown("## Gender association of occupation words")
table = nlp_bias.association_table(nlp_bias.OCCUPATIONS, nlp_bias.MALE_WORDS,
                                   nlp_bias.FEMALE_WORDS, emb)

left, right = st.columns([1.05, 1], gap="large")
with left:
    ui.show_fig(viz.association_bars(table, title="Which way does each word lean?"))
with right:
    ui.show_df(table[["word", "score", "leaning"]], height=400)
    most_male = table.iloc[-1] if not table.empty else None
    most_female = table.iloc[0] if not table.empty else None
    if most_male is not None and most_female is not None:
        st.caption(
            f"Most male-leaning: **{most_male['word']}** ({most_male['score']:+.3f}); "
            f"most female-leaning: **{most_female['word']}** ({most_female['score']:+.3f})."
        )

# --------------------------------------------------------------------------- #
# WEAT
# --------------------------------------------------------------------------- #
st.markdown("## WEAT effect size: career vs family")
weat = nlp_bias.weat_experiment(emb)
weat_frame = pd.DataFrame([r.as_row() for r in weat])
ui.show_df(weat_frame, hide_index=True)

for result in weat:
    if math.isnan(result.effect_size):
        st.write(f"- **{result.concept}:** not computable (too few words in the vocabulary).")
    else:
        direction = "male" if result.effect_size > 0 else "female"
        st.write(
            f"- **{result.concept}:** d = {result.effect_size:+.3f} → "
            f"{nlp_bias.weat_interpretation(result.effect_size)}."
        )

st.caption(
    "A positive d means the concept words sit closer to the male attribute set. "
    "The classical result is that career words lean male and family words lean female."
)

# --------------------------------------------------------------------------- #
# Debiasing demo
# --------------------------------------------------------------------------- #
st.markdown("## Hard debiasing demonstration")
st.markdown(
    "Hard debiasing (Bolukbasi et al., 2016) projects the gender direction out of every "
    "non-gender word vector, then re-measures the association. Run it and compare: the "
    "*projection* onto the gender direction drops to zero by construction, while the "
    "WEAT effect size against male/female word sets usually moves only a little. That gap "
    "is the honest headline of this lab."
)

if st.button("Run hard debiasing and re-measure", type="primary"):
    with st.spinner("Projecting the gender direction out of the vocabulary …"):
        try:
            debiased, direction = nlp_bias.hard_debias(emb)
            after = nlp_bias.weat_experiment(debiased)
            st.session_state["debias_before"] = {r.concept: r.effect_size for r in weat}
            st.session_state["debias_after"] = {r.concept: r.effect_size for r in after}
            st.session_state["debias_table"] = nlp_bias.association_table(
                nlp_bias.OCCUPATIONS, nlp_bias.MALE_WORDS, nlp_bias.FEMALE_WORDS, debiased
            )
            st.session_state["proj_before"] = nlp_bias.direction_scores(
                emb, direction, nlp_bias.OCCUPATIONS
            )
            st.session_state["proj_after"] = nlp_bias.direction_scores(
                debiased, direction, nlp_bias.OCCUPATIONS
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Debiasing failed: {exc}")

before = st.session_state.get("debias_before")
after = st.session_state.get("debias_after")
if before and after:
    ui.show_fig(viz.weat_before_after(before, after))
    comparison = pd.DataFrame(
        [
            {
                "concept pair": concept,
                "before (d)": round(before[concept], 4) if not math.isnan(before[concept]) else None,
                "after (d)": round(after.get(concept, float("nan")), 4),
                "change": round(after.get(concept, float("nan")) - before[concept], 4),
            }
            for concept in before
        ]
    )
    ui.show_df(comparison, hide_index=True)

    debiased_table = st.session_state.get("debias_table")
    if debiased_table is not None:
        with st.expander("Occupation associations after debiasing"):
            ui.show_df(debiased_table[["word", "score", "leaning"]], height=380)

    proj_before = st.session_state.get("proj_before")
    proj_after = st.session_state.get("proj_after")
    if proj_before is not None and proj_after is not None:
        st.markdown("### Projection onto the gender direction")
        merged = proj_before.rename(columns={"gender_projection": "before"}).merge(
            proj_after.rename(columns={"gender_projection": "after"}), on="word", how="inner"
        )
        before_abs = merged["before"].abs().mean()
        after_abs = merged["after"].abs().mean()
        ui.tiles([
            {"label": "Mean |projection| before", "value": ui.fmt(before_abs, 4)},
            {"label": "Mean |projection| after", "value": ui.fmt(after_abs, 4)},
            {"label": "Words neutralised", "value": len(merged)},
        ])
        ui.show_df(merged.head(20), hide_index=True)
        st.caption(
            "The projection is zero after debiasing *by construction* — the operation is "
            "literally a projection. The WEAT score above is a different question: how "
            "the remaining dimensions still relate to male/female word sets."
        )

    ui.callout(
        "<b>Limitations — read this before quoting the numbers.</b> Removing one linear "
        "direction from non-gender words does not remove the association between "
        "career/family words and male/female words: after debiasing the WEAT effect size "
        "above typically stays close to its original value, because the bias is "
        "distributed across many dimensions and not confined to one axis. This is the "
        "'lipstick on a pig' critique (Gonen &amp; Goldberg, 2019). Hard debiasing also "
        "damages useful information, and it says nothing about the corpus or about "
        "downstream models trained on these vectors.",
        kind="warn",
    )

# --------------------------------------------------------------------------- #
# Projection view
# --------------------------------------------------------------------------- #
with st.expander("Word-vector neighbourhood (PCA projection)"):
    words = (nlp_bias.MALE_WORDS[:4] + nlp_bias.FEMALE_WORDS[:4]
             + nlp_bias.CAREER_WORDS[:6] + nlp_bias.FAMILY_WORDS[:6])
    found, matrix = emb.subset(words)
    categories = [nlp_bias.CATEGORY_OF_WORD.get(w, "other") for w in found]
    if len(found) >= 3:
        ui.show_fig(viz.embedding_scatter(found, matrix, categories))
        st.caption("Neighbourhoods are suggestive, not proof: the projection is 2-D of 50.")
    else:
        st.info("Not enough vocabulary items for a projection.")

ui.page_link("pages/7_Report_Export.py", label="Next: export the report →")
ui.footer()
