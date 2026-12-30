import pytest
from ml_ranker import evaluate_supervised


def test_supervised_ranker_uses_train_and_returns_metrics():
    result = evaluate_supervised('test')
    assert result['training_pairs'] > 0
    assert result['evaluation_pairs'] > 0
    assert 'lexical_relevance_score' not in result['features']
    assert len(result['features']) >= 4
    for model_name in ('baseline', 'supervised_ridge'):
        metrics = result[model_name]
        assert 0 <= metrics['mean_ndcg_at_5'] <= 1
        assert 0 <= metrics['mean_precision_at_5'] <= 1
        assert 0 <= metrics['mean_recall_at_5'] <= 1
        assert 0 <= metrics['mean_average_precision'] <= 1
    assert len(result['predictions']) == result['evaluation_pairs']


def test_supervised_ranker_rejects_train_evaluation():
    with pytest.raises(ValueError):
        evaluate_supervised('train')
