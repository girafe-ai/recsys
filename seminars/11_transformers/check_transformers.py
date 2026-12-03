"""Run from this directory: python -m unittest check_transformers -v."""

import ast
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

dataset_namespace = dict(np=np, torch=torch, Dataset=Dataset)
notebook = json.loads(Path(__file__).with_name("seminar.ipynb").read_text())
for cell in notebook["cells"]:
    if "datasets" in cell["metadata"].get("tags", []):
        exec("".join(cell["source"]), dataset_namespace)
SASRecDataset = dataset_namespace["SASRecDataset"]
BERT4RecDataset = dataset_namespace["BERT4RecDataset"]
NextItemDataset = dataset_namespace["NextItemDataset"]
from models import BERT4Rec, SASRec
from training import evaluate, fit


torch.set_num_threads(1)


class DatasetChecks(unittest.TestCase):
    def test_sasrec_shift_and_padding(self):
        sample = SASRecDataset([np.array([1, 2, 3])], num_items=5, max_history=4)[0]
        self.assertEqual(sample["input_ids"].tolist(), [0, 0, 1, 2])
        self.assertEqual(sample["targets"].tolist(), [0, 0, 2, 3])

    def test_sasrec_ce_uses_the_same_targets_without_negatives(self):
        windows = [np.array([1, 2, 3])]
        sampled = SASRecDataset(windows, num_items=5, max_history=4)[0]
        full = SASRecDataset(windows, num_items=5, max_history=4, sample_negatives=False)[0]
        self.assertNotIn("negatives", full)
        for field in ("input_ids", "targets"):
            torch.testing.assert_close(sampled[field], full[field])

    def test_bert_masks_only_real_items(self):
        sample = BERT4RecDataset(
            [np.array([1, 2, 3])], num_items=5, max_history=4,
            mask_probability=1, last_item_probability=0,
        )[0]
        self.assertEqual(sample["input_ids"].tolist(), [6, 6, 6, 0, 0])
        self.assertEqual(sample["targets"].tolist(), [1, 2, 3, 0, 0])

    def test_bert_always_has_a_training_target(self):
        dataset = BERT4RecDataset(
            [np.array([1, 2])], num_items=3, max_history=4,
            mask_probability=0,
        )
        for _ in range(10):
            sample = dataset[0]
            self.assertEqual(int((sample["targets"] > 0).sum()), 1)
            self.assertEqual(int((sample["input_ids"] == 4).sum()), 1)

    def test_next_item_keeps_repeated_target_and_organic_flag(self):
        sample = NextItemDataset([(np.array([2, 1, 2]), 2, True)], 4)[0]
        self.assertEqual(sample["history"].tolist(), [2, 1, 2, 0])
        self.assertEqual(sample["target"].item(), 2)
        self.assertTrue(sample["is_organic"].item())


class NotebookChecks(unittest.TestCase):
    def notebook(self):
        path = Path(__file__).with_name("seminar.ipynb")
        return json.loads(path.read_text())

    def run_cells(self, tag, namespace):
        cells = [cell for cell in self.notebook()["cells"]
                 if tag in cell["metadata"].get("tags", [])]
        self.assertTrue(cells, f"No notebook cells tagged {tag!r}")
        for cell in cells:
            exec("".join(cell["source"]), namespace)
        return namespace

    def prepare_fixture(self, windows_per_user=2):
        rows = []
        for uid in [1, 2]:
            for timestamp in range(40):
                item = (uid - 1) * 4 + timestamp % 4 + 1
                if timestamp == 39:
                    item = 99  # This track must not enter the train catalog.
                rows.append((uid, item, timestamp, timestamp % 2, 100))
        rows.append((1, 101, 10, 0, 100))  # Ambiguous timestamp, keep its first event.
        frame = pl.DataFrame(rows, schema=["uid", "item_id", "timestamp",
                                          "is_organic", "played_ratio_pct"], orient="row")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "listens.parquet"
            frame.write_parquet(path)
            namespace = dict(
                pl=pl, np=np, torch=torch, RAW_PATH=path, MAX_USERS=None,
                MAX_ITEMS=10, SEED=42, MAX_HISTORY=4, MIN_HISTORY=2,
                WINDOWS_PER_USER=windows_per_user, MODEL_CONFIGS={"SASRec": {}, "BERT4Rec": {}},
                display=lambda *args: None,
            )
            return self.run_cells("data-preparation", namespace)

    def test_preparation_is_visible_and_has_no_future_vocabulary(self):
        ns = self.prepare_fixture()
        self.assertNotIn(99, ns["catalog"]["item_id"].to_list())
        self.assertNotIn(101, ns["catalog"]["item_id"].to_list())
        self.assertEqual(ns["timestamp_ties_removed"], 1)
        self.assertEqual(ns["events"].height,
                         ns["events"].unique(subset=["uid", "timestamp"]).height)

    def test_temporal_examples_use_exactly_the_past_prefix(self):
        ns = self.prepare_fixture()
        for _, user in ns["events"].group_by("uid", maintain_order=True):
            items = user["item_idx"].to_numpy()
            timestamps = user["timestamp"].to_numpy()
            for cutoff, examples in [(ns["TRAIN_END"], ns["valid_examples"]),
                                     (ns["VALID_END"], ns["test_examples"])]:
                stop = int(np.searchsorted(timestamps, cutoff))
                self.assertTrue(any(target == items[stop]
                                    and history.tolist() == items[max(0, stop - 4):stop].tolist()
                                    for history, target, _ in examples))

    def test_windows_do_not_cross_user_or_training_boundaries(self):
        ns = self.prepare_fixture(windows_per_user=1)
        self.assertEqual(len(ns["windows"]), len(ns["train_sequences"]))
        for window, sequence in zip(ns["windows"], ns["train_sequences"]):
            self.assertEqual(window.tolist(), sequence[-5:].tolist())

    def test_code_cells_use_english_text(self):
        for cell in self.notebook()["cells"]:
            if cell["cell_type"] == "code":
                self.assertNotRegex("".join(cell["source"]), r"[\u0400-\u04ff]")

    def test_dataset_definitions_are_in_the_notebook(self):
        definitions = set()
        for cell in self.notebook()["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                self.assertNotIn("from sequence_data import", source)
                definitions.update(node.name for node in ast.parse(source).body
                                   if isinstance(node, ast.ClassDef))
        self.assertTrue({"SASRecDataset", "BERT4RecDataset", "NextItemDataset"} <= definitions)

    def test_sampled_candidates_are_unique_and_exclude_target_from_negatives(self):
        ns = dict(np=np, torch=torch, SEED=42, NUM_ITEMS=5, NEGATIVE_SAMPLES=99,
                  valid_examples=[(np.array([2, 3]), 1, True),
                                  (np.array([1, 2]), 5, False)])
        self.run_cells("candidate-sampling", ns)
        for row, example in zip(ns["candidate_ids"].tolist(), ns["valid_examples"]):
            self.assertEqual(row[0], example[1])
            self.assertEqual(sorted(row), [1, 2, 3, 4, 5])

    def test_history_reordering_preserves_last_item_and_multiset(self):
        ns = self.run_cells("history-perturbation", dict(np=np))
        original = np.array([1, 2, 3, 4, 5])
        for mode in ["shuffle", "reverse"]:
            changed = ns["reorder_history"](original, mode, np.random.default_rng(42))
            self.assertEqual(changed[-1], original[-1])
            self.assertEqual(sorted(changed.tolist()), original.tolist())
            self.assertEqual(original.tolist(), [1, 2, 3, 4, 5])

    def test_checkpoint_reload_rejects_changed_training_configuration(self):
        cell = next(cell for cell in self.notebook()["cells"] if cell["id"] == "55b8c98c")
        code = "".join(cell["source"])
        windows = [np.array([1, 2, 3])] * 2
        valid_examples = [(np.array([1, 2]), 3, True)]
        model_configs = {
            name: dict(num_items=5, max_history=3, hidden_dim=8, num_layers=1, dropout=0)
            for name in ("SASRec", "SASRec-CE", "BERT4Rec")
        }
        training_configs = {
            name: dict(max_steps=1, show_progress=False) for name in model_configs
        }
        with tempfile.TemporaryDirectory() as directory:
            ns = dict(
                sha256=sha256, json=json, torch=torch, np=np, fit=fit,
                SASRec=SASRec, BERT4Rec=BERT4Rec,
                sas_dataset=SASRecDataset(windows, 5, 3),
                sas_ce_dataset=SASRecDataset(windows, 5, 3, sample_negatives=False),
                bert_dataset=BERT4RecDataset(windows, 5, 3),
                catalog=pl.DataFrame({"item_id": [101, 102, 103, 104, 105]}),
                training_loader=DataLoader, valid_examples=valid_examples,
                valid_loader=DataLoader(NextItemDataset(valid_examples, 3)),
                MODEL_CONFIGS=model_configs, TRAINING_CONFIGS=training_configs,
                BATCH_SIZE=2, SAS_BATCH_SIZE=2, MODEL_VERSION="test", RUN_DIR=Path(directory),
                TRAIN_MODELS=True, DEVICE=torch.device("cpu"), K=2, SEED=42,
                REVISION="test", TRAIN_END=10, VALID_END=20, MAX_USERS=None, MAX_ITEMS=5,
                WINDOWS_PER_USER=2, MASK_PROBABILITY=0.2, LAST_ITEM_PROBABILITY=1 / 11,
            )
            exec(code, ns)
            trained_histories = ns["histories"]
            ns["TRAIN_MODELS"] = False
            exec(code, ns)
            self.assertEqual(ns["histories"], trained_histories)

            cases = [
                ("training_config", {"TRAINING_CONFIGS": {
                    **training_configs, "BERT4Rec": dict(max_steps=2, show_progress=False),
                }}),
                ("train_batch_size", {"BATCH_SIZE": 1}),
                ("mask_probability", {"MASK_PROBABILITY": 0.8}),
            ]
            for field, changes in cases:
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                    exec(code, {**ns, **changes})


class ModelChecks(unittest.TestCase):
    def model(self, kind):
        torch.manual_seed(7)
        return kind(num_items=5, max_history=5, hidden_dim=8,
                    num_heads=1 if kind is SASRec else 2, num_layers=2, dropout=0)

    def test_sasrec_cannot_read_future_items(self):
        model = self.model(SASRec).eval()
        first = model(torch.tensor([[1, 2, 3, 4]]))
        changed_future = model(torch.tensor([[1, 2, 5, 1]]))
        torch.testing.assert_close(first[:, :2], changed_future[:, :2])

    def test_bert_can_read_right_context(self):
        model = self.model(BERT4Rec).eval()
        first = model(torch.tensor([[6, 2, 3]]))
        changed_future = model(torch.tensor([[6, 2, 5]]))
        self.assertGreater(float((first[:, 0] - changed_future[:, 0]).abs().max().detach()),
                           1e-5)

    def test_padding_does_not_change_real_token_states(self):
        for kind in [SASRec, BERT4Rec]:
            with self.subTest(kind=kind.__name__):
                model = self.model(kind).eval()
                short = model(torch.tensor([[1, 2, 3]]))
                if kind is SASRec:
                    padded = model(torch.tensor([[0, 0, 1, 2, 3]]))
                    torch.testing.assert_close(short, padded[:, -3:])
                else:
                    padded = model(torch.tensor([[1, 2, 3, 0, 0]]))
                    torch.testing.assert_close(short, padded[:, :3])

    def test_bert_inference_reads_appended_mask(self):
        model = self.model(BERT4Rec).eval()
        history = torch.tensor([[1, 2, 0, 0, 0], [3, 4, 5, 1, 2]])
        explicit = torch.tensor([[1, 2, 6, 0, 0, 0], [3, 4, 5, 1, 2, 6]])
        hidden = model(explicit)
        expected = model.item_logits(hidden[torch.arange(2), [2, 5]])
        torch.testing.assert_close(model.predict(history), expected)

    def test_only_catalog_items_are_recommended(self):
        for kind in [SASRec, BERT4Rec]:
            scores = self.model(kind).eval().predict(torch.tensor([[1, 2, 0]]))
            self.assertEqual(tuple(scores.shape), (1, 6))
            self.assertTrue(torch.isneginf(scores[0, 0]))
            self.assertTrue(torch.isfinite(scores[0, 1:]).all())

    def test_loss_has_finite_gradients_with_padding(self):
        for kind, dataset in [
            (SASRec, SASRecDataset([np.array([1, 2, 3])], num_items=5, max_history=5)),
            (BERT4Rec, BERT4RecDataset([np.array([1, 2, 3])], 5, 5, 1)),
        ]:
            with self.subTest(kind=kind.__name__):
                sample = dataset[0]
                model = self.model(kind)
                if kind is SASRec:
                    loss = model.loss(sample["input_ids"][None], sample["targets"][None],
                                      sample["negatives"][None])
                else:
                    loss = model.loss(sample["input_ids"][None], sample["targets"][None])
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all()
                                    for p in model.parameters() if p.grad is not None))


class OriginalArchitectureChecks(unittest.TestCase):
    def test_sasrec_uses_single_head_and_d_wide_relu_ffn(self):
        model = SASRec(num_items=8, hidden_dim=8, num_heads=1, num_layers=1, dropout=0)
        block = model.blocks[0]
        self.assertEqual(block.ffn[0].out_features, 8)
        self.assertIsInstance(block.ffn[1], torch.nn.ReLU)
        with self.assertRaises(ValueError):
            SASRec(num_items=8, hidden_dim=8, num_heads=2)

    def test_sasrec_scales_item_embeddings_by_sqrt_d(self):
        model = SASRec(num_items=4, max_history=3, hidden_dim=4,
                       num_heads=1, num_layers=0, dropout=0)
        model.output_norm = torch.nn.Identity()
        with torch.no_grad():
            model.position_embedding.weight.zero_()
            model.item_embedding.weight[1] = torch.tensor([1., 2., 3., 4.])
        torch.testing.assert_close(model(torch.tensor([[1]]))[0, 0],
                                   torch.tensor([2., 4., 6., 8.]))

    def test_bert_uses_post_ln_and_four_d_wide_gelu_ffn(self):
        model = BERT4Rec(num_items=8, hidden_dim=8, num_heads=2, num_layers=1, dropout=0)
        block = model.blocks[0]
        self.assertEqual(block.ffn[0].out_features, 32)
        self.assertIsInstance(block.ffn[1], torch.nn.GELU)
        with torch.no_grad():
            for parameter in block.attention.parameters():
                parameter.zero_()
            for layer in block.ffn:
                if isinstance(layer, torch.nn.Linear):
                    layer.weight.zero_()
                    layer.bias.zero_()
        x = torch.tensor([[[1., 2., 0., -1., 3., 2., 4., -2.]]])
        expected = block.ffn_norm(block.attention_norm(x))
        torch.testing.assert_close(block(x, torch.zeros(1, 1, dtype=torch.bool)), expected)

    def test_bert_output_has_projection_normalization_and_item_bias(self):
        model = BERT4Rec(num_items=5, hidden_dim=8, num_heads=2, dropout=0).eval()
        self.assertIsInstance(model.output_projection[0], torch.nn.Linear)
        self.assertIsInstance(model.output_projection[1], torch.nn.GELU)
        self.assertIsInstance(model.output_projection[2], torch.nn.LayerNorm)
        hidden = torch.randn(2, 8)
        first = model.item_logits(hidden).detach()
        with torch.no_grad():
            model.output_bias[3] += 2
        second = model.item_logits(hidden).detach()
        torch.testing.assert_close(second[:, 3] - first[:, 3], torch.full((2,), 2.))
        torch.testing.assert_close(second[:, [1, 2, 4, 5]], first[:, [1, 2, 4, 5]])

    def test_sasrec_bce_matches_positive_and_negative_logistic_terms(self):
        model = SASRec(num_items=5, max_history=3, hidden_dim=8,
                       num_heads=1, num_layers=1, dropout=0).eval()
        inputs = torch.tensor([[0, 1, 2]])
        targets = torch.tensor([[0, 2, 3]])
        negatives = torch.tensor([[0, 4, 5]])
        hidden = model(inputs)[targets > 0]
        pos = (hidden * model.item_embedding(targets[targets > 0])).sum(-1)
        neg = (hidden * model.item_embedding(negatives[targets > 0])).sum(-1)
        expected = (torch.nn.functional.softplus(-pos) + torch.nn.functional.softplus(neg)).mean()
        torch.testing.assert_close(model.loss(inputs, targets, negatives), expected)

    def test_sasrec_ce_excludes_pad_from_targets_and_catalog(self):
        model = SASRec(num_items=5, max_history=3, hidden_dim=8, dropout=0)
        inputs = torch.tensor([[0, 1, 2]])
        targets = torch.tensor([[0, 1, 5]])
        scores = model.item_logits(model(inputs))[targets > 0]
        expected = -scores.log_softmax(dim=-1)[torch.arange(2), [1, 5]].mean()
        loss = model.loss(inputs, targets)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(model.item_embedding.weight.grad).all())

    def test_sasrec_left_padding_is_finite_and_preserves_item_positions(self):
        model = SASRec(num_items=5, max_history=5, hidden_dim=8,
                       num_heads=1, num_layers=2, dropout=0).eval()
        short = model(torch.tensor([[1, 2, 3]]))
        padded = model(torch.tensor([[0, 0, 1, 2, 3]]))
        self.assertTrue(torch.isfinite(padded).all())
        torch.testing.assert_close(short, padded[:, -3:])
        torch.testing.assert_close(model.predict(torch.tensor([[1, 2, 3, 0, 0]])),
                                   model.item_logits(padded[:, -1]))

    def test_sasrec_negatives_exclude_full_training_history(self):
        dataset = SASRecDataset([np.array([1, 2, 3])], num_items=6, max_history=4,
                                seen_items=[np.array([1, 2, 3, 4])])
        for _ in range(10):
            sample = dataset[0]
            self.assertEqual(sample["input_ids"].tolist(), [0, 0, 1, 2])
            self.assertEqual(sample["targets"].tolist(), [0, 0, 2, 3])
            self.assertTrue(set(sample["negatives"][sample["targets"] > 0].tolist()) <= {5, 6})

    def test_bert_can_train_on_last_item_only(self):
        dataset = BERT4RecDataset([np.array([1, 2, 3])], num_items=5, max_history=4,
                                  mask_probability=1, last_item_probability=1)
        sample = dataset[0]
        self.assertEqual(sample["input_ids"].tolist(), [1, 2, 6, 0, 0])
        self.assertEqual(sample["targets"].tolist(), [0, 0, 3, 0, 0])

    def test_bert_last_item_training_matches_inference(self):
        windows = [np.array([1, 2, 3]), np.array([2, 3, 4, 5, 1])]
        dataset = BERT4RecDataset(windows, 5, 4, last_item_probability=1)
        model = BERT4Rec(num_items=5, max_history=4, hidden_dim=8,
                         num_layers=1, dropout=0).eval()
        for index, window in enumerate(windows):
            sample = dataset[index]
            history = dataset_namespace["pad_right"](window[:-1], 4)[None]
            masked_position = len(window) - 1
            expected = model.item_logits(model(sample["input_ids"][None])[:, masked_position])
            torch.testing.assert_close(model.predict(history), expected)
            self.assertEqual(sample["targets"][masked_position], window[-1])


class TrainingChecks(unittest.TestCase):
    def short_run(self, **kwargs):
        windows = [np.array([1, 2, 3])] * 4
        train = DataLoader(BERT4RecDataset(windows, 5, 3), batch_size=2)
        valid = DataLoader(NextItemDataset([(np.array([1, 2]), 3, True)], 3))
        model = BERT4Rec(num_items=5, max_history=3, hidden_dim=8,
                         num_layers=1, dropout=0)
        return fit(model, train, valid, "cpu", k=2, show_progress=False, **kwargs)

    def test_early_stopping_waits_for_minimum_training_steps(self):
        metrics = [0.1, 0.1, 0.1, 0.1, 0.5, 0.5, 0.5]
        evaluations = [{"all": {"n": 1, "HR@2": value, "NDCG@2": value}}
                       for value in metrics]
        with patch("training.evaluate", side_effect=evaluations):
            history = self.short_run(epochs=10, patience=2, min_steps=10)
        self.assertEqual(len(history), 7)
        self.assertEqual(history[4]["NDCG@2"], 0.5)
        self.assertEqual(history[-1]["optimizer_steps"], 14)

    def test_step_budget_overrides_epochs_and_stops_at_exact_step(self):
        history = self.short_run(epochs=1, max_steps=5, patience=10,
                                 warmup_steps=1)
        self.assertEqual(len(history), 3)
        self.assertEqual([row["optimizer_steps"] for row in history], [2, 4, 5])
        self.assertEqual(history[-1]["learning_rate"], 0)

    def test_minimum_steps_cannot_exceed_total_budget(self):
        with self.assertRaisesRegex(ValueError, "min_steps"):
            self.short_run(epochs=1, min_steps=3)

    def test_full_catalog_metrics_and_repeat_slices(self):
        examples = [(np.array([1, 2]), 2, True),
                    (np.array([1, 2]), 3, False)]
        loader = DataLoader(NextItemDataset(examples, 3), batch_size=2)

        def score(history):
            # The repeated target 2 is ranked first; new target 3 is second.
            return torch.tensor([[-torch.inf, 0., 3., 2.]]).expand(len(history), -1)

        result = evaluate(score, loader, device="cpu", k=2, show_progress=False)
        self.assertEqual(result["all"]["HR@2"], 1)
        self.assertAlmostEqual(result["all"]["NDCG@2"],
                               (1 + 1 / np.log2(3)) / 2, places=6)
        self.assertEqual(result["repeat"]["n"], 1)
        self.assertEqual(result["novel"]["n"], 1)
        self.assertEqual(result["organic"]["HR@2"], 1)

    def test_empty_metric_slices_have_no_estimate(self):
        loader = DataLoader(NextItemDataset([(np.array([1]), 2, True)], 2))
        result = evaluate(
            lambda history: torch.tensor([[-torch.inf, 0., 1.]]),
            loader, device="cpu", k=1, show_progress=False,
        )
        self.assertEqual(result["repeat"]["n"], 0)
        self.assertIsNone(result["repeat"]["NDCG@1"])

    def test_fit_writes_reloadable_best_checkpoint(self):
        torch.manual_seed(2)
        windows = [np.array([1, 2, 3, 1, 2])] * 8
        train = DataLoader(SASRecDataset(windows, num_items=5, max_history=4), batch_size=4)
        validation = DataLoader(NextItemDataset([(np.array([1, 2]), 3, True)], 4))
        config = dict(num_items=5, max_history=4, hidden_dim=8,
                      num_heads=1, num_layers=1, dropout=0)
        model = SASRec(**config)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sasrec.pt"
            history = fit(model, train, validation, device="cpu", epochs=2,
                          learning_rate=0.01, patience=2, k=2,
                          checkpoint_path=path, show_progress=False)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            reloaded = SASRec(**config)
            reloaded.load_state_dict(saved["state_dict"])
        self.assertEqual(len(history), 2)
        self.assertEqual(saved["best_epoch"],
                         max(history, key=lambda row: row["NDCG@2"])["epoch"])
        for key, weight in model.state_dict().items():
            torch.testing.assert_close(weight, reloaded.state_dict()[key])

    def test_both_objectives_learn_a_small_cyclic_dataset(self):
        windows = [np.array([1, 2, 3, 1, 2, 3])] * 8
        for kind, dataset in [
            (SASRec, SASRecDataset(windows, num_items=5, max_history=5)),
            (BERT4Rec, BERT4RecDataset(windows, 5, 5, 0.3)),
        ]:
            with self.subTest(kind=kind.__name__):
                torch.manual_seed(1)
                model = kind(num_items=5, max_history=5, hidden_dim=16,
                             num_heads=1 if kind is SASRec else 2, num_layers=1, dropout=0)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
                losses = []
                for _ in range(60):
                    batch = next(iter(DataLoader(dataset, batch_size=8)))
                    if kind is SASRec:
                        loss = model.loss(batch["input_ids"], batch["targets"], batch["negatives"])
                    else:
                        loss = model.loss(batch["input_ids"], batch["targets"])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    losses.append(float(loss.detach()))
                self.assertLess(np.mean(losses[-10:]), np.mean(losses[:10]) * 0.4)
                prediction = model.eval().predict(torch.tensor([[1, 2, 0, 0, 0]]))
                if kind is SASRec:
                    self.assertGreater(prediction[0, 3].item(), prediction[0, 4:].max().item())
                else:
                    self.assertEqual(prediction.argmax(-1).item(), 3)


if __name__ == "__main__":
    unittest.main()
