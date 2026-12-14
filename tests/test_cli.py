import csv
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src import predict, validate
from src.preprocessing import NONE, load_test_csv


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.input = self.root / "новый тест.csv"
        self.individual = self.root / "outputs" / "answer_individual.csv"
        self.original = self.root / "outputs" / "answer.csv"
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

    def test_individual_default_without_archive(self):
        with (
            patch.object(validate, "load", side_effect=AssertionError),
            patch.object(predict, "predict", return_value=["12,5к", NONE]) as model,
        ):
            predict.main(self.args)
            validate.main(self.args)
        rows = model.call_args.args[0]
        self.assertEqual(rows[0].messages[0]["text"], " За 12,5к заберу? ")
        self.assertEqual(
            self.individual.read_text(encoding="utf-8"),
            'chat_id,target_price\n00001,"12,5к"\n00002,NONE\n',
        )
        self.assertEqual(self.original.read_bytes(), b"existing file")

    def test_custom_path_and_repeated_run(self):
        out = self.root / "results" / "individual.csv"
        args = [*self.args, "--output", str(out)]
        with patch.object(predict, "predict", return_value=["12,5к", NONE]):
            predict.main(args)
            before = out.stat().st_mtime_ns
            predict.main(args)
        self.assertEqual(out.stat().st_mtime_ns, before)
        validate.main(args)
        self.assertFalse(self.individual.exists())
        out.write_text("chat_id,target_price\n00001,NONE\n", encoding="utf-8")
        with self.assertRaises(SystemExit):
            validate.main(args)

    def test_no_overwrite_of_existing_files(self):
        for path in (self.original, self.input):
            before = path.read_bytes()
            with (
                self.subTest(path=path),
                patch.object(predict, "predict", return_value=[NONE, NONE]),
                self.assertRaises(SystemExit) as failure,
            ):
                predict.main([*self.args, "--output", str(path)])
            self.assertEqual(failure.exception.code, 2)
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_ids_and_empty_file_fail_before_prediction(self):
        for ids in ((), ("",), ("  ",), ("0001", "0001")):
            self.write_test(ids)
            with self.subTest(ids=ids), patch.object(predict, "predict") as model:
                with self.assertRaises(SystemExit):
                    predict.main(self.args)
                model.assert_not_called()
        self.assertFalse(self.individual.exists())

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

    def test_invalid_predictions_leave_no_file(self):
        with (
            patch.object(predict, "predict", return_value=[NONE, "12,5к"]),
            self.assertRaises(SystemExit),
        ):
            predict.main(self.args)
        self.assertFalse(self.individual.exists())

    def test_archive_still_requires_3349_rows(self):
        with (
            patch.object(validate, "load", return_value=load_test_csv(self.input)),
            patch.object(predict, "predict") as model,
        ):
            for command in (predict.main, validate.main):
                with self.assertRaises(SystemExit):
                    command([])
            model.assert_not_called()
        self.assertEqual(self.original.read_bytes(), b"existing file")
