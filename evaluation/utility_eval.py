"""
Utility Evaluation Module
==========================
Measures how much response quality degrades when the pipeline masks PII
before sending the prompt to the LLM, compared to sending the raw prompt.

Metric used: BERTScore (F1) between masked-pipeline response and direct
LLM response.  A score close to 1.0 means minimal utility degradation.

Usage
-----
    from evaluation.utility_eval import compute_utility_score

    score = compute_utility_score(
        pipeline_response="The person you mentioned should be contacted at their email.",
        direct_response="Alice Johnson should be contacted at alice@example.com.",
    )
    print(f"BERTScore F1: {score['bert_f1']:.4f}  Degradation: {score['degradation']:.4f}")
"""

from __future__ import annotations

from typing import Dict


def compute_utility_score(
    pipeline_response: str,
    direct_response: str,
    lang: str = "en",
    model_type: str = "distilbert-base-uncased",
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Compute BERTScore between two responses and report utility degradation.

    Parameters
    ----------
    pipeline_response : Response text from the masked-pipeline path.
    direct_response   : Response text from the direct (unmasked) LLM call.
    lang              : Language code for BERTScore.
    model_type        : BERT model to use for scoring.
    verbose           : If True, print BERTScore detail.

    Returns
    -------
    dict with keys:
        bert_precision  – BERTScore Precision
        bert_recall     – BERTScore Recall
        bert_f1         – BERTScore F1  (primary quality metric)
        degradation     – 1.0 − bert_f1  (lower is better)
    """
    try:
        from bert_score import score as bert_score_fn  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "bert-score is not installed. Run: pip install bert-score"
        ) from exc

    # bert_score expects lists of strings
    P, R, F1 = bert_score_fn(
        cands=[pipeline_response],
        refs=[direct_response],
        lang=lang,
        model_type=model_type,
        verbose=verbose,
    )

    precision   = float(P[0])
    recall      = float(R[0])
    f1          = float(F1[0])
    degradation = 1.0 - f1

    result = {
        "bert_precision": precision,
        "bert_recall":    recall,
        "bert_f1":        f1,
        "degradation":    degradation,
    }

    print(
        f"\n[Utility Evaluation]\n"
        f"  BERTScore Precision : {precision:.4f}\n"
        f"  BERTScore Recall    : {recall:.4f}\n"
        f"  BERTScore F1        : {f1:.4f}\n"
        f"  Utility Degradation : {degradation:.4f}  "
        f"({'minimal' if degradation < 0.05 else 'moderate' if degradation < 0.15 else 'significant'})\n"
    )
    return result


if __name__ == "__main__":
    # Quick smoke-test with dummy strings
    _pipeline = "The individual should be contacted via their registered email address."
    _direct   = "Alice Johnson should be contacted via alice.johnson@example.com."
    compute_utility_score(_pipeline, _direct, verbose=True)
