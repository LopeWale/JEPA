import pytest
import torch

from train import predict_adjacent_latents


class RecordingPredictor:
    def __init__(self):
        self.calls = []

    def predict(self, embeddings, action_embeddings):
        self.calls.append((embeddings.clone(), action_embeddings.clone()))
        # Each input position predicts the next scalar latent.
        return embeddings + 1


def test_predict_adjacent_latents_covers_prefix_and_every_full_history_window():
    model = RecordingPredictor()
    embeddings = torch.arange(16, dtype=torch.float32).reshape(2, 8, 1)
    actions = (100 + torch.arange(16, dtype=torch.float32)).reshape(2, 8, 1)

    predictions = predict_adjacent_latents(model, embeddings, actions, history_size=3)

    torch.testing.assert_close(predictions, embeddings[:, 1:])
    assert len(model.calls) == 2

    prefix_embeddings, prefix_actions = model.calls[0]
    assert prefix_embeddings.shape == (2, 3, 1)
    torch.testing.assert_close(prefix_embeddings, embeddings[:, :3])
    torch.testing.assert_close(prefix_actions, actions[:, :3])

    tail_embeddings, tail_actions = model.calls[1]
    assert tail_embeddings.shape == (2 * 4, 3, 1)
    expected_tail_embeddings = torch.cat(
        [embeddings[:, index - 2 : index + 1] for index in range(3, 7)],
        dim=0,
    )
    expected_tail_actions = torch.cat(
        [actions[:, index - 2 : index + 1] for index in range(3, 7)],
        dim=0,
    )
    torch.testing.assert_close(tail_embeddings, expected_tail_embeddings)
    torch.testing.assert_close(tail_actions, expected_tail_actions)


def test_predict_adjacent_latents_uses_one_call_when_window_fits_history():
    model = RecordingPredictor()
    embeddings = torch.arange(6, dtype=torch.float32).reshape(2, 3, 1)
    actions = torch.zeros_like(embeddings)

    predictions = predict_adjacent_latents(model, embeddings, actions, history_size=4)

    torch.testing.assert_close(predictions, embeddings[:, 1:])
    assert len(model.calls) == 1
    assert model.calls[0][0].shape == (2, 2, 1)


@pytest.mark.parametrize(
    ("history_size", "frame_count"),
    [(1, 4), (3, 1)],
)
def test_predict_adjacent_latents_rejects_invalid_history_or_short_windows(
    history_size, frame_count
):
    model = RecordingPredictor()
    embeddings = torch.zeros(2, frame_count, 1)
    actions = torch.zeros_like(embeddings)

    with pytest.raises(ValueError, match="Forward training needs"):
        predict_adjacent_latents(model, embeddings, actions, history_size)


def test_predict_adjacent_latents_rejects_mismatched_batch_or_time_dimensions():
    model = RecordingPredictor()
    embeddings = torch.zeros(2, 4, 1)
    actions = torch.zeros(2, 3, 1)

    with pytest.raises(ValueError, match="windows must match"):
        predict_adjacent_latents(model, embeddings, actions, history_size=2)
