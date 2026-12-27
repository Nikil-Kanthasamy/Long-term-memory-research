import importlib.util
import unittest

try:
    import torch as _torch  # noqa: F401
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class TinyLMCheckpointSecurityTests(unittest.TestCase):
    def test_chat_cli_preflights_database_checkpoint_alias_before_loading(self):
        from pathlib import Path
        source = (
            Path(__file__).resolve().parents[1] / "scripts" / "chat_tiny_lm.py"
        ).read_text(encoding="utf-8")
        self.assertIn("validate_distinct_output_paths(", source)
        self.assertLess(
            source.index("validate_distinct_output_paths("),
            source.index("load_checkpoint(args.checkpoint"),
        )
        self.assertIn('if args.top_k < 1:', source)
        self.assertIn('if not math.isfinite(args.temperature)', source)

    def test_tiny_lm_scripts_never_enable_unrestricted_checkpoint_loading(self):
        from pathlib import Path
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        tiny_lm_scripts = (
            "chat_tiny_lm.py",
            "evaluate_tiny_lm.py",
            "evaluate_tiny_lm_joint_span_penalties.py",
            "evaluate_tiny_lm_memory_qa.py",
            "train_tiny_lm_boundary_span.py",
            "train_tiny_lm_joint_span.py",
            "train_tiny_lm_sft.py",
            "train_tiny_lm_span_copy.py",
        )
        for name in tiny_lm_scripts:
            source = (scripts / name).read_text(encoding="utf-8")
            with self.subTest(script=name):
                self.assertNotIn("weights_only=False", source)
                self.assertIn("load_checkpoint(", source)


@unittest.skipUnless(TORCH_AVAILABLE, "optional PyTorch dependency is not installed")
class TinyLanguageModelTests(unittest.TestCase):
    def test_chat_cli_rejects_database_aliasing_checkpoint_before_loading(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from scripts import chat_tiny_lm

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            checkpoint.write_bytes(b"checkpoint-bytes")
            with patch.object(sys, "argv", [
                "chat_tiny_lm", "--user", "alice", "--question", "hello",
                "--checkpoint", str(checkpoint), "--database", str(checkpoint),
            ]), patch.object(chat_tiny_lm, "load_checkpoint") as loader:
                with self.assertRaises(SystemExit):
                    chat_tiny_lm.main()
            self.assertEqual(checkpoint.read_bytes(), b"checkpoint-bytes")
            loader.assert_not_called()

    def test_chat_cli_rejects_invalid_top_k_before_database_initialization(self):
        import sys
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from scripts import chat_tiny_lm

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            database = Path(directory) / "memory.sqlite3"
            checkpoint.write_bytes(b"checkpoint-bytes")
            with patch.object(sys, "argv", [
                "chat_tiny_lm", "--user", "alice", "--question", "hello",
                "--checkpoint", str(checkpoint), "--database", str(database),
                "--top-k", "0",
            ]), patch.object(chat_tiny_lm, "load_checkpoint") as loader:
                with self.assertRaises(SystemExit):
                    chat_tiny_lm.main()
            self.assertFalse(database.exists())
            loader.assert_not_called()

    def test_checkpoint_tokenizer_metadata_must_be_explicit_or_opted_into_legacy(self):
        from src.ltm.tiny_lm import ByteTokenizer, tokenizer_from_checkpoint

        self.assertIsInstance(
            tokenizer_from_checkpoint({"tokenizer": "utf8-byte-v1"}),
            ByteTokenizer,
        )
        with self.assertRaisesRegex(ValueError, "missing tokenizer metadata"):
            tokenizer_from_checkpoint({"config": {}, "state_dict": {}})
        self.assertIsInstance(
            tokenizer_from_checkpoint(
                {"config": {"vocab_size": 256}, "state_dict": {}}, allow_legacy_missing=True
            ),
            ByteTokenizer,
        )
        with self.assertRaisesRegex(ValueError, "unsupported or malformed"):
            tokenizer_from_checkpoint({"tokenizer": {"type": "unknown"}})

    def test_byte_only_span_pipeline_rejects_bpe_and_missing_tokenizer_metadata(self):
        from src.ltm.tiny_lm import ByteTokenizer, byte_tokenizer_from_checkpoint

        self.assertIsInstance(
            byte_tokenizer_from_checkpoint({"tokenizer": "utf8-byte-v1"}),
            ByteTokenizer,
        )
        with self.assertRaisesRegex(ValueError, "byte-BPE checkpoints"):
            byte_tokenizer_from_checkpoint({
                "tokenizer": {
                    "type": "byte-bpe-v1",
                    "vocab_size": 256,
                    "merges": [],
                }
            })
        with self.assertRaisesRegex(ValueError, "missing tokenizer metadata"):
            byte_tokenizer_from_checkpoint({"config": {}, "state_dict": {}})

    def test_tokenizer_metadata_must_match_checkpoint_model_vocabulary(self):
        from src.ltm.tiny_lm import tokenizer_from_checkpoint

        with self.assertRaisesRegex(ValueError, "does not match tokenizer metadata"):
            tokenizer_from_checkpoint({
                "config": {"vocab_size": 257},
                "tokenizer": {
                    "type": "byte-bpe-v1",
                    "vocab_size": 256,
                    "merges": [],
                },
            })
        with self.assertRaisesRegex(ValueError, "at least 256"):
            tokenizer_from_checkpoint({
                "model": {"config": {"vocab_size": 255}},
                "tokenizer": "utf8-byte-v1",
            })

    def test_tiny_lm_checkpoint_loads_with_weights_only_mode(self):
        import tempfile
        import torch
        from pathlib import Path
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig, load_checkpoint

        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0, copy_enabled=True,
        ))
        payload = {
            **model.checkpoint(),
            "step": 7,
            "best_val_loss": 1.25,
            "tokenizer": {
                "type": "byte-bpe-v1",
                "vocab_size": 256,
                "merges": [],
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "safe.pt"
            torch.save(payload, path)
            restored = load_checkpoint(path)
        self.assertEqual(restored["step"], 7)
        self.assertEqual(restored["tokenizer"]["type"], "byte-bpe-v1")
        rebuilt = TinyLanguageModel.from_checkpoint(restored)
        self.assertEqual(rebuilt.config, model.config)

    def test_tiny_lm_checkpoint_loader_does_not_fallback_to_pickle(self):
        import tempfile
        import torch
        from pathlib import Path
        from unittest.mock import patch
        from src.ltm.tiny_lm import load_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.pt"
            path.write_bytes(b"not a checkpoint")
            with patch("src.ltm.tiny_lm.torch.load", side_effect=RuntimeError("unsafe global")) as load:
                with self.assertRaisesRegex(RuntimeError, "unsafe global"):
                    load_checkpoint(path)
            self.assertEqual(load.call_count, 1)
            self.assertTrue(load.call_args.kwargs["weights_only"])

    def test_byte_bpe_tokenizer_round_trip_and_compression(self):
        from src.ltm.bpe_tokenizer import ByteBPETokenizer
        sample = "memory memory memory stores persistent facts. café 🧠"
        tokenizer = ByteBPETokenizer.train(sample * 20, vocab_size=300)
        encoded = tokenizer.encode(sample)
        self.assertEqual(tokenizer.decode(encoded), sample)
        self.assertLess(len(encoded), len(sample.encode("utf-8")))
        restored = ByteBPETokenizer.from_dict(tokenizer.to_dict())
        self.assertEqual(restored.encode(sample), encoded)
        self.assertEqual(restored.vocab_size, tokenizer.vocab_size)

    def test_bpe_tokenizer_training_is_deterministic(self):
        from src.ltm.bpe_tokenizer import ByteBPETokenizer
        corpus = "the memory system stores facts\n" * 30
        first = ByteBPETokenizer.train(corpus, vocab_size=280)
        second = ByteBPETokenizer.train(corpus, vocab_size=280)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_bpe_memory_prompt_and_sft_preserve_context(self):
        from src.ltm.bpe_tokenizer import ByteBPETokenizer
        from src.ltm.tiny_lm import build_memory_prompt
        from scripts.train_tiny_lm_sft import encode_example
        memory = "SQLite stores persistent project memories."
        question = "Where are project memories stored?"
        tokenizer = ByteBPETokenizer.train((memory + " " + question) * 20, vocab_size=300)
        prompt = build_memory_prompt(question, [memory], 128, tokenizer=tokenizer)
        self.assertIn(memory, prompt)
        self.assertIn(question, prompt)
        inputs, labels = encode_example(
            f"M:{memory}\nQ:{question}\nA:", "SQLite.", 128, tokenizer
        )
        self.assertIn(question, tokenizer.decode(inputs))
        self.assertIn(memory, tokenizer.decode(inputs))
        self.assertTrue(any(label >= 0 for label in labels))

    def test_automatic_train_validation_split_preserves_utf8_boundaries(self):
        from scripts.train_tiny_lm import split_utf8_training_validation

        raw = ("memory 🧠 café — facts\n" * 10).encode("utf-8")
        training, validation = split_utf8_training_validation(raw)
        self.assertEqual(training + validation, raw)
        self.assertTrue(training.decode("utf-8"))
        self.assertTrue(validation.decode("utf-8"))
        self.assertEqual(
            training.decode("utf-8") + validation.decode("utf-8"),
            raw.decode("utf-8"),
        )

    def test_automatic_train_validation_split_rejects_invalid_fraction(self):
        from scripts.train_tiny_lm import split_utf8_training_validation

        for fraction in (0, 1, True, float("nan"), float("inf"), "0.9"):
            with self.subTest(fraction=fraction):
                with self.assertRaisesRegex(ValueError, "training fraction"):
                    split_utf8_training_validation(b"corpus", fraction)

    def test_explicit_validation_corpus_must_be_distinct_from_training(self):
        import tempfile
        from pathlib import Path
        from scripts.train_tiny_lm import validate_explicit_validation_source

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            training = root / "train.txt"
            validation = root / "validation.txt"
            training.write_text("same corpus", encoding="utf-8")
            validation.write_text("same corpus", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "byte-identical"):
                validate_explicit_validation_source(
                    training, validation, b"same corpus", b"same corpus"
                )
            with self.assertRaisesRegex(ValueError, "different files"):
                validate_explicit_validation_source(
                    training, training, b"train", b"validation"
                )
            validation.write_text("independent holdout", encoding="utf-8")
            validate_explicit_validation_source(
                training, validation, b"training", b"independent holdout"
            )

    def test_byte_tokenizer_round_trip(self):
        from src.ltm.tiny_lm import ByteTokenizer
        sample = "Memory works: café 🧠"
        self.assertEqual(ByteTokenizer.decode(ByteTokenizer.encode(sample)), sample)

    def test_byte_tokenizer_decode_rejects_invalid_token_ids(self):
        from src.ltm.tiny_lm import ByteTokenizer

        for token_ids in ([True], [1.0], [-1], [256], ["1"]):
            with self.subTest(token_ids=token_ids):
                with self.assertRaisesRegex(ValueError, "outside the tokenizer vocabulary"):
                    ByteTokenizer.decode(token_ids)


    def test_memory_prompt_keeps_evidence_and_question_within_context(self):
        from src.ltm.tiny_lm import ByteTokenizer, build_memory_prompt
        memory = "SQLite stores long-term memories."
        question = "Where are persistent memories saved?"
        prompt = build_memory_prompt(question, [memory], 128, include_memory=True)
        self.assertLessEqual(len(ByteTokenizer.encode(prompt)), 96)
        self.assertIn(memory, prompt)
        self.assertIn(question, prompt)

    def test_memory_prompt_rejects_invalid_parameters(self):
        from src.ltm.tiny_lm import build_memory_prompt

        invalid = (
            ({"block_size": True}, "block_size must be a positive integer"),
            ({"block_size": 0}, "block_size must be a positive integer"),
            ({"reserve_new_tokens": True}, "reserve_new_tokens must be a non-negative integer"),
            ({"reserve_new_tokens": -1}, "reserve_new_tokens must be a non-negative integer"),
            ({"reserve_new_tokens": 1.5}, "reserve_new_tokens must be a non-negative integer"),
            ({"include_memory": 1}, "include_memory must be a boolean"),
            ({"question": None}, "question must be a string"),
        )
        for overrides, message in invalid:
            kwargs = {"question": "Q", "memories": [], "block_size": 32}
            kwargs.update(overrides)
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    build_memory_prompt(**kwargs)

    def test_memory_prompt_without_memory_is_compact(self):
        from src.ltm.tiny_lm import ByteTokenizer, build_memory_prompt
        question = "What is the training objective?"
        prompt = build_memory_prompt(question, [], 128, include_memory=False)
        self.assertLessEqual(len(ByteTokenizer.encode(prompt)), 128)
        self.assertIn(question, prompt)
        self.assertNotIn("M:", prompt)

    def test_generation_rejects_invalid_sampling_controls(self):
        import math
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig

        model = TinyLanguageModel(TinyLMConfig(
            block_size=16, d_model=16, n_heads=4, n_layers=1, dropout=0.0,
        ))
        prompt = torch.tensor([[1, 2, 3]])
        for value in (-1, 1.5, True, "2"):
            with self.subTest(max_new_tokens=value):
                with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                    model.generate(prompt, max_new_tokens=value)
        for value in (0, -0.1, math.nan, math.inf, True, "0.8"):
            with self.subTest(temperature=value):
                with self.assertRaisesRegex(ValueError, "temperature"):
                    model.generate(prompt, temperature=value)
        for value in (-1, 1.5, True, "4"):
            with self.subTest(top_k=value):
                with self.assertRaisesRegex(ValueError, "top_k"):
                    model.generate(prompt, top_k=value)

    def test_generation_rejects_invalid_input_tensors_and_stop_sequences(self):
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig

        model = TinyLanguageModel(TinyLMConfig(
            block_size=16, d_model=16, n_heads=4, n_layers=1, dropout=0.0,
        ))
        invalid_inputs = (
            torch.tensor([1, 2, 3]),
            torch.empty((1, 0), dtype=torch.long),
            torch.empty((0, 3), dtype=torch.long),
            torch.tensor([[1.0, 2.0]]),
            [[1, 2]],
        )
        for value in invalid_inputs:
            with self.subTest(input_ids=repr(value)):
                with self.assertRaisesRegex(ValueError, "input_ids"):
                    model.generate(value, max_new_tokens=1)
        for value in ([-1], [256], [True], "12", torch.tensor([1, 2])):
            with self.subTest(stop_sequence_ids=repr(value)):
                with self.assertRaisesRegex(ValueError, "stop_sequence_ids"):
                    model.generate(torch.tensor([[1, 2]]), max_new_tokens=1,
                                   stop_sequence_ids=value)

    def test_transformer_forward_loss_and_generation(self):
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig

        config = TinyLMConfig(block_size=16, d_model=32, n_heads=4, n_layers=2, dropout=0.0)
        model = TinyLanguageModel(config)
        inputs = torch.randint(0, 256, (2, 12))
        targets = torch.randint(0, 256, (2, 12))
        logits, loss = model(inputs, targets)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertTrue(torch.isfinite(loss).item())
        generated = model.generate(inputs[:1, :4], max_new_tokens=3, temperature=1.0, top_k=10)
        self.assertEqual(tuple(generated.shape), (1, 7))

    def test_causal_copy_head_produces_normalized_distribution_and_gradients(self):
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig

        torch.manual_seed(23)
        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0, copy_enabled=True,
        ))
        inputs = torch.tensor([[ord("M"), ord(":"), ord("A"), ord("B"), ord("Q")]])
        targets = torch.tensor([[ord(":"), ord("A"), ord("B"), ord("Q"), ord("A")]])
        logits, loss = model(inputs, targets)
        probabilities = torch.softmax(logits, dim=-1)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.allclose(
            probabilities.sum(dim=-1),
            torch.ones_like(probabilities[..., 0]),
            atol=1e-5,
        ))
        loss.backward()
        self.assertIsNotNone(model.copy_query.weight.grad)
        self.assertIsNotNone(model.copy_gate.weight.grad)
        self.assertGreater(float(model.copy_query.weight.grad.abs().sum()), 0.0)

    def test_tiny_lm_config_rejects_invalid_dimensions_and_dropout(self):
        from src.ltm.tiny_lm import TinyLMConfig

        invalid = [
            ({"n_heads": 0}, "n_heads must be a positive integer"),
            ({"d_model": 15, "n_heads": 4}, "d_model must be divisible by n_heads"),
            ({"vocab_size": 255}, "vocab_size must be at least 256"),
            ({"block_size": True}, "block_size must be a positive integer"),
            ({"dropout": float("nan")}, "dropout must be finite"),
            ({"dropout": 1.1}, "dropout must be finite"),
            ({"copy_enabled": 1}, "copy_enabled must be a boolean"),
        ]
        for overrides, message in invalid:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    TinyLMConfig(**overrides)

    def test_tiny_lm_checkpoint_format_version_and_legacy_compatibility(self):
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig

        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        ))
        checkpoint = model.checkpoint()
        self.assertEqual(checkpoint["format_version"], 1)
        self.assertEqual(TinyLanguageModel.from_checkpoint(checkpoint).config, model.config)

        legacy_checkpoint = dict(checkpoint)
        legacy_checkpoint.pop("format_version")
        self.assertEqual(
            TinyLanguageModel.from_checkpoint(legacy_checkpoint).config,
            model.config,
        )
        unsupported = dict(checkpoint, format_version=2)
        with self.assertRaisesRegex(ValueError, "unsupported TinyLM checkpoint format"):
            TinyLanguageModel.from_checkpoint(unsupported)
        malformed = dict(checkpoint, state_dict=[])
        with self.assertRaisesRegex(ValueError, "state_dict must be an object"):
            TinyLanguageModel.from_checkpoint(malformed)

    def test_copy_head_is_opt_in_and_checkpoint_config_round_trips(self):
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig
        baseline = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        ))
        self.assertFalse(hasattr(baseline, "copy_query"))
        copy_model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0, copy_enabled=True,
        ))
        restored = TinyLanguageModel.from_checkpoint(copy_model.checkpoint())
        self.assertTrue(restored.config.copy_enabled)
        self.assertTrue(hasattr(restored, "copy_query"))

    def test_generation_accepts_multi_token_stop_sequence(self):
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig
        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        ))
        prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
        from unittest.mock import patch
        with patch("torch.multinomial", side_effect=[
            torch.tensor([[255]]), torch.tensor([[254]]),
        ]):
            generated = model.generate(
                prompt, max_new_tokens=4, temperature=1.0, top_k=1,
                stop_sequence_ids=[255, 254],
            )
        self.assertEqual(generated.size(1), prompt.size(1) + 2)
        self.assertEqual(generated[0, -2:].tolist(), [255, 254])


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is not installed")
class TinyLMSupervisedTuningTests(unittest.TestCase):
    def test_sft_loader_parses_a_stable_text_snapshot(self):
        from scripts.train_tiny_lm_sft import load_examples_text

        rows = load_examples_text('{"prompt":"Q:","response":"A"}\\n')
        self.assertEqual(rows, [{"prompt": "Q:", "response": "A"}])

    def test_sft_loader_rejects_non_object_jsonl_rows(self):
        import tempfile
        from pathlib import Path
        from scripts.train_tiny_lm_sft import load_examples

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text('"scalar"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 1: expected a JSON object"):
                load_examples(path)

    def test_prompt_labels_are_masked_and_answer_labels_remain(self):
        from scripts.train_tiny_lm_sft import encode_example
        prompt = "Q:"
        response = "A"
        inputs, labels = encode_example(prompt, response, 32)
        self.assertEqual(len(inputs), len(labels))
        self.assertEqual(labels[:len(prompt.encode()) - 1], [-100])
        self.assertIn(ord("A"), labels)

    def test_memory_sft_example_preserves_fact_and_question(self):
        from scripts.train_tiny_lm_sft import encode_example
        from src.ltm.tiny_lm import ByteTokenizer
        memory = "SQLite stores persistent memories."
        question = "Where are memories stored?"
        prompt = f"M:{memory}\nQ:{question}\nA:"
        inputs, labels = encode_example(prompt, "SQLite.", 128)
        decoded_prompt = ByteTokenizer.decode(inputs)
        self.assertIn(memory, decoded_prompt)
        self.assertIn(question, decoded_prompt)
        self.assertIn(ord("S"), labels)

    def test_batch_padding_is_ignored(self):
        import torch
        from scripts.train_tiny_lm_sft import make_batch
        rows = [
            {"prompt": "Q:1 A:", "response": "one"},
            {"prompt": "Q:2 A:", "response": "two longer"},
        ]
        x, labels = make_batch(rows, 32, "cpu")
        self.assertEqual(tuple(x.shape), tuple(labels.shape))
        self.assertTrue((labels == -100).any().item())

    def test_memory_qa_evaluator_reports_both_conditions(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_tiny_lm_memory_qa import load_cases, normalize
        self.assertEqual(normalize("SQLite Database!"), "sqlite database")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text(json.dumps({"question": "Where?", "memories": ["SQLite"], "expected_answer": "SQLite"}) + "\n", encoding="utf-8")
            self.assertEqual(len(load_cases(path)), 1)

    def test_evaluator_uses_shared_memory_prompt_builder(self):
        from scripts.evaluate_tiny_lm_memory_qa import build_condition_prompts
        from src.ltm.tiny_lm import TinyLMConfig
        question = "Where are persistent memories saved?"
        evidence = [{"content": "SQLite stores persistent memories."}]
        prompts = build_condition_prompts(question, evidence, 128)
        self.assertIn(question, prompts["memory"])
        self.assertIn("SQLite stores persistent memories.", prompts["memory"])
        self.assertIn(question, prompts["no_memory"])
        self.assertNotIn("SQLite stores", prompts["no_memory"])

    def test_evaluator_builds_irrelevant_memory_control(self):
        from scripts.evaluate_tiny_lm_memory_qa import build_condition_prompts
        question = "Which database stores the memories?"
        relevant = [{"content": "Long-term memories are stored in SQLite."}]
        distractor = ["The model uses a decoder-only Transformer."]
        prompts = build_condition_prompts(
            question, relevant, 128, distractor_memories=distractor
        )
        self.assertIn("SQLite", prompts["memory"])
        self.assertNotIn("SQLite", prompts["irrelevant_memory"])
        self.assertIn("decoder-only Transformer", prompts["irrelevant_memory"])
        self.assertIn(question, prompts["irrelevant_memory"])

    def test_evaluator_prefers_curated_irrelevant_memories(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_tiny_lm_memory_qa import load_cases, build_condition_prompts
        from src.ltm.tiny_lm import ByteTokenizer
        case = {
            "id": "curated",
            "question": "Which database stores memories?",
            "memories": ["Memories are stored in SQLite."],
            "irrelevant_memories": ["The model uses a decoder-only Transformer."],
            "expected_answer": "SQLite",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            path.write_text(json.dumps(case) + "\n", encoding="utf-8")
            loaded = load_cases(path)
        self.assertEqual(loaded[0]["irrelevant_memories"], case["irrelevant_memories"])
        prompts = build_condition_prompts(
            case["question"], [{"content": case["memories"][0]}], 128,
            ByteTokenizer(), distractor_memories=loaded[0]["irrelevant_memories"],
        )
        self.assertIn("decoder-only Transformer", prompts["irrelevant_memory"])
        self.assertNotIn("SQLite", prompts["irrelevant_memory"])

    def test_retrieval_only_evidence_baseline(self):
        from scripts.evaluate_tiny_lm_memory_qa import retrieval_only_evidence
        from scripts.evaluate_tiny_lm_memory_qa import normalize
        retrieved = [
            {"content": "Long-term memories are stored in a SQLite database."},
            {"content": "The first prototype uses lexical memory retrieval."},
        ]
        evidence = retrieval_only_evidence(retrieved)
        self.assertIn("SQLite database", evidence)
        self.assertIn("lexical memory retrieval", evidence)
        self.assertIn("sqlite database", normalize(evidence))

    def test_teacher_forced_gold_answer_score_is_finite_and_token_counted(self):
        import torch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig, ByteTokenizer
        from scripts.evaluate_tiny_lm_memory_qa import score_expected_response

        torch.manual_seed(7)
        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=32, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        ))
        result = score_expected_response(
            model, ByteTokenizer(), "M:SQLite\nQ:Where?\nA:",
            "SQLite", "cpu",
        )
        self.assertTrue(torch.isfinite(torch.tensor(result["mean_nll"])).item())
        self.assertGreater(result["perplexity"], 0)
        self.assertEqual(result["token_count"], len("SQLite\n".encode("utf-8")))

    def test_retrieval_evidence_hit_is_separate_from_generation(self):
        from scripts.evaluate_tiny_lm_memory_qa import retrieval_contains_expected
        retrieved = [{"content": "Long-term memories are stored in a SQLite database."}]
        self.assertTrue(retrieval_contains_expected(retrieved, "SQLite database"))
        self.assertFalse(retrieval_contains_expected(retrieved, "PostgreSQL"))
        self.assertFalse(retrieval_contains_expected(retrieved, ""))
        self.assertFalse(retrieval_contains_expected(
            [{"content": "The configured interval is 145 minutes."}], "45 minutes"
        ))


    def test_answer_matching_requires_complete_token_boundaries(self):
        from scripts.evaluate_tiny_lm_memory_qa import contains_normalized_answer
        self.assertTrue(contains_normalized_answer(
            "Answer: 45 minutes.", "45 minutes"
        ))
        self.assertTrue(contains_normalized_answer(
            "The format is newline-delimited JSON.", "newline-delimited JSON"
        ))
        self.assertFalse(contains_normalized_answer("145 minutes", "45 minutes"))
        self.assertFalse(contains_normalized_answer("SQLite3", "SQLite"))
        self.assertFalse(contains_normalized_answer("The answer is absent.", ""))

    def test_expanded_instruction_and_heldout_sets_are_distinct(self):
        from scripts.train_tiny_lm_sft import load_examples
        from scripts.evaluate_tiny_lm_memory_qa import load_cases
        training = load_examples("examples/tiny_lm_sft_demo.jsonl")
        heldout = load_cases("examples/tiny_lm_memory_qa_eval.jsonl")
        self.assertGreaterEqual(len(training), 40)
        self.assertGreaterEqual(len({row["prompt"] for row in training}), 40)
        self.assertGreaterEqual(len(heldout), 12)
        self.assertEqual(len({row["id"] for row in heldout}), len(heldout))

    def test_unseen_fact_evaluation_is_disjoint_from_sft_facts(self):
        from scripts.train_tiny_lm_sft import load_examples
        from scripts.evaluate_tiny_lm_memory_qa import load_cases
        training = load_examples("examples/tiny_lm_sft_demo.jsonl")
        heldout = load_cases("examples/tiny_lm_memory_qa_unseen_facts.jsonl")
        training_text = " ".join(row["prompt"] + " " + row["response"] for row in training).lower()
        self.assertEqual(len(heldout), 64)
        self.assertEqual(len({row["id"] for row in heldout}), 64)
        clusters = {row["fact_cluster_id"] for row in heldout}
        self.assertEqual(len(clusters), 32)
        self.assertTrue(all(sum(row["fact_cluster_id"] == cluster for row in heldout) == 2 for cluster in clusters))
        for row in heldout:
            self.assertNotIn(row["expected_answer"].lower(), training_text)
            self.assertNotIn(row["memories"][0].lower(), training_text)
            self.assertTrue(row["irrelevant_memories"])
            self.assertNotIn(row["expected_answer"].lower(), " ".join(row["irrelevant_memories"]).lower())

    def test_generated_memory_grounding_sft_is_deterministic_and_value_disjoint(self):
        from scripts.generate_memory_sft import build_examples
        from scripts.train_tiny_lm_sft import load_examples
        from scripts.evaluate_tiny_lm_memory_qa import load_cases
        generated = build_examples()
        self.assertEqual(len(generated), 288)
        self.assertEqual(len({row["id"] for row in generated}), 288)
        self.assertEqual(generated, build_examples())
        self.assertEqual(len({row["prompt"] for row in generated}), 288)
        self.assertEqual(len({row["response"] for row in generated}), 16)
        self.assertEqual(len({row["prompt"].splitlines()[0] for row in generated}), 48)
        training = load_examples("examples/tiny_lm_sft_demo.jsonl")
        heldout = load_cases("examples/tiny_lm_memory_qa_unseen_facts.jsonl")
        training_text = " ".join(
            row["prompt"] + " " + row["response"] for row in training + generated
        ).lower()
        for case in heldout:
            self.assertNotIn(case["expected_answer"].lower(), training_text)
            self.assertNotIn(case["memories"][0].lower(), training_text)
        for row in generated:
            self.assertIn("M:", row["prompt"])
            self.assertIn("\nQ:", row["prompt"])
            self.assertTrue(row["response"].strip())

    def test_generated_answer_token_f1_reports_partial_overlap(self):
        from scripts.evaluate_tiny_lm_memory_qa import token_f1
        self.assertEqual(token_f1("SQLite database", "SQLite database"), 1.0)
        self.assertAlmostEqual(token_f1("SQLite only", "SQLite database"), 0.5)
        self.assertEqual(token_f1("unrelated output", "SQLite database"), 0.0)
        self.assertEqual(token_f1("", "SQLite"), 0.0)

    def test_generate_answer_stops_on_newline_after_prompt_boundary(self):
        import torch
        from unittest.mock import patch
        from src.ltm.tiny_lm import TinyLanguageModel, TinyLMConfig, ByteTokenizer
        from scripts.evaluate_tiny_lm_memory_qa import generate_answer

        model = TinyLanguageModel(TinyLMConfig(
            vocab_size=256, block_size=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        ))
        # Force the first generated byte to newline; it should stop immediately.
        with patch("torch.argmax", return_value=torch.tensor([[10]])) as argmax:
            answer = generate_answer(
                model, ByteTokenizer(), "Q:where?\nA:", 8, "cpu"
            )
        self.assertEqual(answer, "")
        self.assertEqual(argmax.call_count, 1)


    def test_fact_cluster_bootstrap_resamples_clusters_not_paraphrases(self):
        from scripts.evaluate_tiny_lm_memory_qa import cluster_bootstrap_delta
        rows = [
            {"case_id": "a1", "fact_cluster_id": "A", "memory": {"score": 2.0}, "no_memory": {"score": 1.0}},
            {"case_id": "b1", "fact_cluster_id": "B", "memory": {"score": 0.0}, "no_memory": {"score": 1.0}},
            {"case_id": "b2", "fact_cluster_id": "B", "memory": {"score": 0.0}, "no_memory": {"score": 1.0}},
            {"case_id": "b3", "fact_cluster_id": "B", "memory": {"score": 0.0}, "no_memory": {"score": 1.0}},
        ]
        first = cluster_bootstrap_delta(rows, "memory", "no_memory", "score", replicates=500, seed=17)
        second = cluster_bootstrap_delta(rows, "memory", "no_memory", "score", replicates=500, seed=17)
        self.assertEqual(first, second)
        self.assertEqual(first["clusters"], 2)
        self.assertAlmostEqual(first["mean_delta"], 0.0)
        self.assertEqual(first["positive_delta_clusters"], 1)
        self.assertEqual(first["negative_delta_clusters"], 1)

    def test_fact_cluster_bootstrap_rejects_invalid_replicate_counts(self):
        from scripts.evaluate_tiny_lm_memory_qa import cluster_bootstrap_delta
        rows = [{
            "case_id": "a",
            "fact_cluster_id": "A",
            "memory": {"score": 1.0},
            "no_memory": {"score": 0.0},
        }]
        for invalid in (0, -1, True, 1.5):
            with self.subTest(replicates=invalid):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    cluster_bootstrap_delta(
                        rows, "memory", "no_memory", "score",
                        replicates=invalid,
                    )

    def test_memory_qa_loader_parses_text_snapshot(self):
        from scripts.evaluate_tiny_lm_memory_qa import load_cases_text

        cases = load_cases_text(
            '{"question":"Where?","expected_answer":"SQLite","memories":["SQLite stores memories."]}\\n'
        )
        self.assertEqual(cases[0]["expected_answer"], "SQLite")

    def test_memory_qa_loader_rejects_invalid_case_metadata(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_tiny_lm_memory_qa import load_cases

        invalid_cases = [
            ({"question": " ", "expected_answer": "A"}, "question must be a non-empty string"),
            ({"question": "Q", "expected_answer": ""}, "expected_answer must be a non-empty string"),
            ({"question": "Q", "expected_answer": "A", "id": ""}, "id must be a non-empty string"),
            ({"question": "Q", "expected_answer": "A", "fact_cluster_id": ""}, "fact_cluster_id must be a non-empty string"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            for case, message in invalid_cases:
                with self.subTest(case=case):
                    path.write_text(json.dumps(case) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_cases(path)

            duplicate_cases = [
                {"id": "same", "question": "Q1", "expected_answer": "A1"},
                {"id": "same", "question": "Q2", "expected_answer": "A2"},
            ]
            path.write_text(
                "\n".join(json.dumps(case) for case in duplicate_cases) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate evaluation case id"):
                load_cases(path)

    def test_unseen_fact_clusters_have_two_paraphrases_each(self):
        from scripts.evaluate_tiny_lm_memory_qa import load_cases
        cases = load_cases("examples/tiny_lm_memory_qa_unseen_facts.jsonl")
        by_cluster = {}
        for case in cases:
            by_cluster.setdefault(case["fact_cluster_id"], []).append(case)
        self.assertEqual(len(by_cluster), 32)
        self.assertTrue(all(len(rows) == 2 for rows in by_cluster.values()))
        self.assertTrue(all(
            rows[0]["expected_answer"] == rows[1]["expected_answer"]
            and rows[0]["memories"] == rows[1]["memories"]
            for rows in by_cluster.values()
        ))


    def test_curated_answer_aliases_match_paraphrases_without_partial_substrings(self):
        from scripts.evaluate_tiny_lm_memory_qa import (
            accepted_answer_references, contains_any_accepted_answer,
            max_accepted_token_f1, retrieval_contains_expected,
        )
        case = {
            "expected_answer": "37 minutes",
            "accepted_answers": ["37 minutes", "every thirty-seven minutes", "a 37-minute interval"],
        }
        aliases = accepted_answer_references(case)
        self.assertTrue(contains_any_accepted_answer(
            "The worker runs every thirty-seven minutes.", aliases
        ))
        self.assertFalse(contains_any_accepted_answer("137 minutes", aliases))
        self.assertGreater(max_accepted_token_f1(
            "The worker runs every thirty-seven minutes.", aliases
        ), 0.5)
        self.assertTrue(retrieval_contains_expected(
            [{"content": "The background sync runs every thirty-seven minutes."}],
            aliases,
        ))

    def test_answer_alias_loader_requires_canonical_answer_and_valid_strings(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.evaluate_tiny_lm_memory_qa import load_cases
        invalid = [
            {"question": "Q", "expected_answer": "A", "accepted_answers": []},
            {"question": "Q", "expected_answer": "A", "accepted_answers": ["B"]},
            {"question": "Q", "expected_answer": "A", "accepted_answers": ["A", " "]},
            {"question": "Q", "expected_answer": "A", "accepted_answers": "A"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.jsonl"
            for case in invalid:
                path.write_text(json.dumps(case) + "\n", encoding="utf-8")
                with self.subTest(case=case):
                    with self.assertRaises(ValueError):
                        load_cases(path)


    def test_paraphrase_alias_fixture_has_balanced_fact_clusters_and_curated_rubrics(self):
        from scripts.evaluate_tiny_lm_memory_qa import load_cases, accepted_answer_references
        cases = load_cases("examples/tiny_lm_memory_qa_paraphrase_alias_eval.jsonl")
        self.assertEqual(len(cases), 16)
        clusters = {}
        for case in cases:
            clusters.setdefault(case["fact_cluster_id"], []).append(case)
            aliases = accepted_answer_references(case)
            self.assertGreaterEqual(len(aliases), 2)
            self.assertIn(case["expected_answer"], aliases)
            self.assertTrue(case["memories"])
            self.assertTrue(case["irrelevant_memories"])
        self.assertEqual(len(clusters), 8)
        self.assertTrue(all(len(rows) == 2 for rows in clusters.values()))
        self.assertTrue(all(
            rows[0]["expected_answer"] == rows[1]["expected_answer"]
            and rows[0]["memories"] == rows[1]["memories"]
            for rows in clusters.values()
        ))

if __name__ == "__main__":
    unittest.main()
