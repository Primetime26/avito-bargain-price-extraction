import csv
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import predict, train, train_v4, validate
from src.preprocessing import NONE, load_test_csv


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.input = self.root / "новый тест.csv"
        self.individual = self.root / "outputs" / "answer_individual.csv"
        self.original = self.root / "outputs" / "answer.csv"
        self.final_individual = self.original.parent / "final" / self.individual.name
        self.original.parent.mkdir()
        self.original.write_bytes(b"existing file")
        self.enterContext(patch.object(validate, "ANSWER", self.original))
        self.enterContext(patch.object(validate, "INDIVIDUAL_ANSWER", self.individual))
        self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.args = ["--input", str(self.input)]
        self.write_test()

    def write_test(self, ids=("00001", "00002")):
        with self.input.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["chat_id", "vertical", "payload"])
            for i, key in enumerate(ids):
                messages = [{"side": bool(i), "text": " За 12,5к заберу? "}]
                writer.writerow(
                    [key, "Goods", json.dumps(messages, ensure_ascii=False)]
                )

    def test_default_training_uses_v4(self):
        with (
            patch.object(train_v4, "main") as final,
            patch.object(train, "train_v1") as legacy,
            patch("sys.argv", ["src.train", "--jobs", "3"]),
        ):
            train.main()
            final.assert_called_once_with()
            legacy.assert_not_called()
            with patch("sys.argv", ["src.train", "--v1"]):
                train.main()
            legacy.assert_called_once_with()

    def test_default_and_explicit_v4_match_without_replacing_v1(self):
        rows = load_test_csv(self.input)
        with (
            patch.object(validate, "load", return_value=rows),
            patch.object(validate, "ARCHIVE_SIZE", len(rows)),
            patch.object(predict, "predict_v1", side_effect=AssertionError),
            patch.object(predict, "predict_v5", side_effect=AssertionError),
            patch.object(predict, "predict_v4", return_value=["12,5к", NONE]),
        ):
            self.assertEqual(predict.predict(rows), ["12,5к", NONE])
            for args in ([], ["--v4"]):
                predict.main(args)
                validate.main(args)
        final = self.original.parent / "final" / "answer.csv"
        self.assertEqual(
            final.read_bytes(), self.original.with_stem("answer_v4").read_bytes()
        )
        self.assertEqual(self.original.read_bytes(), b"existing file")

    def test_v1_legacy_selection(self):
        args = [*self.args, "--v1"]
        with (
            patch.object(predict, "predict_v1", return_value=["12,5к", NONE]) as v1,
            patch.object(predict, "predict_v4", side_effect=AssertionError),
        ):
            predict.main(args)
            validate.main(args)
            v1.assert_called_once()
            self.assertTrue(self.individual.exists())
            with self.assertRaises(SystemExit):
                predict.main([*args, "--v4"])

    def test_individual_default_without_archive(self):
        with (
            patch.object(validate, "load", side_effect=AssertionError),
            patch.object(predict, "predict_v4", return_value=["12,5к", NONE]) as model,
        ):
            predict.main(self.args)
            validate.main(self.args)
        rows = model.call_args.args[0]
        self.assertEqual(rows[0].messages[0]["text"], " За 12,5к заберу? ")
        self.assertEqual(
            self.final_individual.read_text(encoding="utf-8"),
            'chat_id,target_price\n00001,"12,5к"\n00002,NONE\n',
        )
        self.assertEqual(self.original.read_bytes(), b"existing file")

    def test_custom_path_and_repeated_run(self):
        out = self.root / "results" / "individual.csv"
        args = [*self.args, "--output", str(out)]
        with patch.object(predict, "predict_v4", return_value=["12,5к", NONE]):
            predict.main(args)
            before = out.stat().st_mtime_ns
            predict.main(args)
        self.assertEqual(out.stat().st_mtime_ns, before)
        validate.main(args)
        self.assertFalse(self.individual.exists())
        self.assertFalse(self.final_individual.exists())
        out.write_text("chat_id,target_price\n00001,NONE\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            validate.main(args)

    def test_v5_is_separate_from_control_and_individual(self):
        rows = load_test_csv(self.input)
        control = self.original.with_stem("answer_v4")
        control.write_bytes(b"control")
        archive = self.original.with_stem("answer_v5")
        individual = self.individual.with_stem("answer_individual_v5")
        with (
            patch.object(validate, "load", return_value=rows),
            patch.object(validate, "ARCHIVE_SIZE", len(rows)),
            patch.object(predict, "predict_v5", return_value=["12,5к", NONE]),
        ):
            for args in (["--v5"], [*self.args, "--v5"]):
                predict.main(args)
                validate.main(args)
            with self.assertRaises(SystemExit):
                predict.main(["--v5", "--output", str(control)])
            with self.assertRaises(SystemExit):
                predict.main(["--v4", "--v5"])
        self.assertEqual(archive.read_bytes(), individual.read_bytes())
        self.assertIn('00001,"12,5к"', archive.read_text(encoding="utf-8"))
        self.assertEqual(control.read_bytes(), b"control")

    def test_v4_archive_and_individual_do_not_overwrite(self):
        rows = load_test_csv(self.input)
        with (
            patch.object(validate, "load", return_value=rows),
            patch.object(validate, "ARCHIVE_SIZE", len(rows)),
            patch.object(predict, "predict_v4", return_value=["12,5к", NONE]),
        ):
            for args in (["--v4"], [*self.args, "--v4"]):
                predict.main(args)
                validate.main(args)
            with self.assertRaises(SystemExit):
                predict.main(["--v4", "--output", str(self.original)])
        archive = self.original.with_stem("answer_v4")
        individual = self.individual.with_stem("answer_individual_v4")
        self.assertEqual(archive.read_bytes(), individual.read_bytes())
        self.assertEqual(self.original.read_bytes(), b"existing file")
        for flag in ("--v2", "--v3"):
            with self.assertRaises(SystemExit):
                validate.main(["--v4", flag])

    def test_v3_uses_a_separate_output(self):
        flags = [*self.args, "--v3"]
        with patch.object(predict, "predict_v3", return_value=["12,5к", NONE]):
            predict.main(flags)
            validate.main(flags)
        self.assertTrue(self.individual.with_stem("answer_individual_v3").exists())
        self.assertFalse(self.individual.with_stem("answer_individual_v2").exists())
        self.assertEqual(self.original.read_bytes(), b"existing file")
        with self.assertRaises(SystemExit):
            predict.main([*flags, "--v2"])

    def test_v2_uses_distinct_defaults(self):
        individual_v2 = self.individual.with_stem("answer_individual_v2")
        archive_v2 = self.original.with_stem("answer_v2")
        rows = load_test_csv(self.input)
        with (
            patch.object(validate, "load", return_value=rows),
            patch.object(validate, "ARCHIVE_SIZE", len(rows)),
            patch.object(predict, "predict_v4", side_effect=AssertionError),
            patch.object(predict, "predict_v2", return_value=["12,5к", NONE]),
        ):
            for args in (["--v2"], [*self.args, "--v2"]):
                predict.main(args)
                validate.main(args)
            with self.assertRaises(SystemExit):
                predict.main(["--v2", "--output", str(self.original)])
        self.assertEqual(individual_v2.read_bytes(), archive_v2.read_bytes())
        self.assertFalse(self.individual.exists())
        self.assertFalse(self.final_individual.exists())
        self.assertEqual(self.original.read_bytes(), b"existing file")

    def test_no_overwrite_of_existing_files(self):
        for path in (self.original, self.input):
            before = path.read_bytes()
            with (
                self.subTest(path=path),
                patch.object(predict, "predict_v4", return_value=[NONE, NONE]),
                self.assertRaises(SystemExit) as failure,
            ):
                predict.main([*self.args, "--output", str(path)])
            self.assertEqual(failure.exception.code, 2)
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_ids_and_empty_file_fail_before_prediction(self):
        for ids in ((), ("",), ("  ",), ("0001", "0001")):
            self.write_test(ids)
            with self.subTest(ids=ids), patch.object(predict, "predict_v4") as model:
                with self.assertRaises(SystemExit):
                    predict.main(self.args)
                model.assert_not_called()
        self.assertFalse(self.individual.exists())
        self.assertFalse(self.final_individual.exists())

    def test_malformed_csv_is_rejected(self):
        for line in (
            "1,Goods,[]",
            "chat_id,vertical,payload\n1,Goods",
            "chat_id,vertical,payload\n1,Unknown,[]",
            "chat_id,vertical,payload\n1,Goods,invalid",
            "chat_id,vertical,payload\n1,Goods,[{}]",
        ):
            self.input.write_text(line, encoding="utf-8")
            with self.subTest(line=line), self.assertRaises(SystemExit):
                predict.main(self.args)
        self.assertNotIn("invalid", self.errors.getvalue())
        self.assertFalse(self.individual.exists())
        self.assertFalse(self.final_individual.exists())

    def test_invalid_predictions_leave_no_file(self):
        with (
            patch.object(predict, "predict_v4", return_value=[NONE, "12,5к"]),
            self.assertRaises(SystemExit),
        ):
            predict.main(self.args)
        self.assertFalse(self.individual.exists())
        self.assertFalse(self.final_individual.exists())

    def test_archive_still_requires_3349_rows(self):
        with (
            patch.object(validate, "load", return_value=load_test_csv(self.input)),
            patch.object(predict, "predict_v4") as model,
        ):
            for command in (predict.main, validate.main):
                with self.assertRaises(SystemExit):
                    command([])
            model.assert_not_called()
        self.assertEqual(self.original.read_bytes(), b"existing file")
