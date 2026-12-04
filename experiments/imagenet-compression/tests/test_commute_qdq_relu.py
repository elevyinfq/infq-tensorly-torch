"""Tests for the opt-in ONNX Q/DQ-ReLU transformation."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper, numpy_helper

SCRIPT = Path(__file__).resolve().parents[1] / 'commute_qdq_relu.py'
spec = importlib.util.spec_from_file_location('commute_qdq_relu', SCRIPT)
rewrite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rewrite)


def graph(zero=0, mismatch=False, extra_consumer=False, output_intermediate=False, collision=False):
    initializers = [numpy_helper.from_array(np.array(0.1, np.float32), 'scale'),
                    numpy_helper.from_array(np.array(zero, np.int8), 'zero'),
                    numpy_helper.from_array(np.array(0.2, np.float32), 'second_scale'),
                    numpy_helper.from_array(np.array(0, np.int8), 'second_zero')]
    dq_scale = 'second_scale' if mismatch else 'scale'
    nodes = [helper.make_node('QuantizeLinear', ['x', 'scale', 'zero'], ['q'], name='q'),
             helper.make_node('DequantizeLinear', ['q', dq_scale, 'zero'], ['d'], name='dq'),
             helper.make_node('Relu', ['d'], ['r'], name='relu'),
             helper.make_node('QuantizeLinear', ['r', 'second_scale', 'second_zero'], ['out'], name='q2')]
    outputs = [helper.make_tensor_value_info('out', TensorProto.INT8, [6])]
    if extra_consumer:
        nodes.append(helper.make_node('Identity', ['d'], ['other']))
        outputs.append(helper.make_tensor_value_info('other', TensorProto.FLOAT, [6]))
    if output_intermediate:
        outputs.append(helper.make_tensor_value_info('d', TensorProto.FLOAT, [6]))
    if collision:
        initializers.append(numpy_helper.from_array(np.array(0, np.float32), 'r__pre_q'))
    g = helper.make_graph(nodes, 'test', [helper.make_tensor_value_info('x', TensorProto.FLOAT, [6])], outputs, initializers)
    return helper.make_model(g, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)


class RewriteTests(unittest.TestCase):
    def test_equivalence_and_structure(self):
        original = graph(); changed = onnx.ModelProto(); changed.CopyFrom(original)
        self.assertEqual(rewrite.rewrite(changed), ['relu'])
        self.assertEqual([n.op_type for n in changed.graph.node], ['Relu', 'QuantizeLinear', 'DequantizeLinear', 'QuantizeLinear'])
        x = np.array([-2, -0.25, -0.01, 0, 0.25, 2], np.float32)
        before = ort.InferenceSession(original.SerializeToString(), providers=['CPUExecutionProvider']).run(None, {'x': x})
        after = ort.InferenceSession(changed.SerializeToString(), providers=['CPUExecutionProvider']).run(None, {'x': x})
        for a, b in zip(before, after): np.testing.assert_array_equal(a, b)

    def test_unsafe_chains_are_skipped(self):
        for kw in ({'zero': 1}, {'mismatch': True}, {'extra_consumer': True}, {'output_intermediate': True}):
            with self.subTest(**kw):
                m = graph(**kw); self.assertEqual(rewrite.rewrite(m), [])
                self.assertEqual([n.op_type for n in m.graph.node[:4]], ['QuantizeLinear', 'DequantizeLinear', 'Relu', 'QuantizeLinear'])

    def test_control_flow_capture_and_new_opsets_rejected(self):
        m = graph()
        branch = helper.make_graph([helper.make_node('Identity', ['q'], ['captured'])], 'branch', [],
                                   [helper.make_tensor_value_info('captured', TensorProto.INT8, [6])])
        m.graph.input.append(helper.make_tensor_value_info('cond', TensorProto.BOOL, []))
        m.graph.node.append(helper.make_node('If', ['cond'], ['if_out'], then_branch=branch, else_branch=branch))
        m.graph.output.append(helper.make_tensor_value_info('if_out', TensorProto.INT8, [6]))
        onnx.checker.check_model(m)
        with self.assertRaisesRegex(ValueError, 'nested'):
            rewrite.rewrite(m)
        for version, input_type in ((13, TensorProto.INT32), (23, TensorProto.FLOAT)):
            m = graph(); m.opset_import[0].version = version; m.graph.input[0].type.tensor_type.elem_type = input_type
            with self.assertRaisesRegex(ValueError, 'opset 17'):
                rewrite.rewrite(m)

    def test_external_data_rejected(self):
        model = graph()
        tensor = model.graph.initializer[0]
        tensor.data_location = TensorProto.EXTERNAL
        with self.assertRaisesRegex(ValueError, 'external tensor'):
            rewrite.reject_external_tensors(model)

    def test_name_collision_fails(self):
        with self.assertRaisesRegex(ValueError, 'collide'):
            rewrite.rewrite(graph(collision=True))

    def test_cli_checks_count_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as d:
            inp = Path(d) / 'in.onnx'; out = Path(d) / 'out.onnx'; report = Path(d) / 'report.json'; onnx.save(graph(), inp)
            cmd = [sys.executable, str(SCRIPT), '--onnx', str(inp), '--output', str(out), '--report', str(report)]
            failure = subprocess.run(cmd + ['--expected-count', '2'], capture_output=True)
            self.assertNotEqual(failure.returncode, 0); self.assertFalse(out.exists()); self.assertFalse(report.exists())
            subprocess.run(cmd + ['--expected-count', '1'], check=True, capture_output=True)
            prior = out.read_bytes(); failure = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(failure.returncode, 0); self.assertEqual(out.read_bytes(), prior)


if __name__ == '__main__':
    unittest.main()
