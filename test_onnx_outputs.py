"""Run from the repository root with python -m unittest test_onnx_outputs."""

import unittest

from onnx import TensorProto, helper

from train import olll_metadata
from hep_olll import olllValidator as validator


class OutputConventionTests(unittest.TestCase):
    def check_graph(self, loss, width, expected_error=None, **params):
        features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 2])
        predictions = helper.make_tensor_value_info("nLLs", TensorProto.FLOAT, [None, width])
        graph = helper.make_graph([], "shape_test", [features], [predictions])
        data = {
            "x_min": [0, 0], "x_max": [1, 1],
            "y_min": [0] * 4, "y_max": [1] * 4,
            "model_parameters": {"out_shape": 4, **params},
        }
        if loss is not None:
            data["model_parameters"]["loss"] = loss
        with self.subTest(validator=validator.__name__, loss=loss, width=width):
            report = validator.Report("test")
            validator.check_bounds(data, report, helper.make_model(graph))
            errors = [i["code"] for i in report.issues if i["severity"] == "ERROR"]
            self.assertEqual(errors, [expected_error] if expected_error else [])

    def test_loss_and_width(self):
        for loss, width in (("MSE", 4), ("HETEROSC", 8), ("MAE_TO_HETEROSC", 8), (None, 8)):
            self.assertEqual(olll_metadata.graph_outputs(loss), width)
            self.check_graph(loss, width)
            self.check_graph(loss, 12 - width, "GRAPH_DIM")

    def test_inconsistent_metadata(self):
        self.check_graph("MSE", 4, "OUTPUT_CONVENTION", graph_outputs=8)
        self.check_graph("HETEROSC", 8, "OUTPUT_CONVENTION", graph_outputs=4)

    def test_unknown_width(self):
        self.check_graph("MSE", None, "OUTPUT_CONVENTION")
