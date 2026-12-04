"""Optionally commute symmetric INT8 Q/DQ across ReLU in an ONNX graph.

This separate, opt-in tool never changes its input. For finite activation values,
Relu(Dequantize(Quantize(x))) equals Dequantize(Quantize(Relu(x))) when Q and
DQ share the same positive scalar scale and signed zero point 0. Numeric equality
is not raw-bit equality, including signed zero. This is a graph
identity, not a promise of identical TensorRT results: a rebuilt engine may use
different fusion, precision and tactics. Validate each engine independently.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def rewrite(model):
    """Rewrite guarded top-level Q-DQ-ReLU-Q chains; return changed ReLU names."""
    imports = [(item.domain, item.version) for item in model.opset_import if item.domain in ('', 'ai.onnx')]
    if imports != [('', 17)] or model.functions:
        raise ValueError('only standard ONNX opset 17 without local functions is supported')
    for node in model.graph.node:
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                raise ValueError('nested ONNX graphs are not supported')
    onnx.checker.check_model(model, full_check=True)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {value.name: value.type.tensor_type.elem_type for value in
             list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info)}
    nodes = list(model.graph.node)
    producers = {output: node for node in nodes for output in node.output if output}
    consumers = defaultdict(list)
    for node in nodes:
        for value in node.input:
            if value:
                consumers[value].append(node)
    initializers = {item.name: item for item in model.graph.initializer}
    graph_outputs = {item.name for item in model.graph.output}
    used = {name for node in nodes for name in list(node.input) + list(node.output)}
    used.update(item.name for item in model.graph.input)
    used.update(initializers)
    used.update(graph_outputs)
    moves = {}
    removed = set()
    changed = []
    for relu in nodes:
        if relu.domain not in ('', 'ai.onnx') or relu.op_type != 'Relu' or len(relu.input) != 1 or len(relu.output) != 1:
            continue
        after = consumers[relu.output[0]]
        if (relu.output[0] in graph_outputs or len(after) != 1 or
                after[0].domain not in ('', 'ai.onnx') or after[0].op_type != 'QuantizeLinear'):
            continue
        dq = producers.get(relu.input[0])
        if dq is None or dq.domain not in ('', 'ai.onnx') or dq.op_type != 'DequantizeLinear' or len(dq.input) != 3 or len(dq.output) != 1:
            continue
        q = producers.get(dq.input[0])
        if q is None or q.domain not in ('', 'ai.onnx') or q.op_type != 'QuantizeLinear' or len(q.input) != 3 or len(q.output) != 1:
            continue
        if (any(attr.name != 'axis' for attr in list(q.attribute) + list(dq.attribute)) or
                any(types.get(name) != onnx.TensorProto.FLOAT for name in
                    (q.input[0], dq.output[0], relu.output[0]))):
            continue
        if (q.output[0] in graph_outputs or dq.output[0] in graph_outputs or
                len(consumers[q.output[0]]) != 1 or len(consumers[dq.output[0]]) != 1 or
                q.input[1:] != dq.input[1:]):
            continue
        scale = initializers.get(q.input[1]); zero = initializers.get(q.input[2])
        if scale is None or zero is None:
            continue
        s = numpy_helper.to_array(scale); z = numpy_helper.to_array(zero)
        if (s.dtype != np.float32 or s.ndim != 0 or not np.isfinite(s) or s <= 0 or
                z.dtype != np.int8 or z.ndim != 0 or z != 0):
            continue
        new = relu.output[0] + '__pre_q'
        if new in used:
            raise ValueError(f'rewrite would collide with existing tensor {new!r}')
        used.add(new)
        relu.input[0] = q.input[0]
        q.input[0] = new
        dq.output[0] = relu.output[0]
        relu.output[0] = new
        moves[id(q)] = relu
        removed.add(id(relu))
        changed.append(relu.name)
    # One pass preserves the original ordering while placing each moved Relu
    # immediately before its Q. Do not use names as identity: they can repeat.
    ordered = []
    for node in nodes:
        if id(node) in removed:
            continue
        if id(node) in moves:
            ordered.append(moves[id(node)])
        ordered.append(node)
    del model.graph.node[:]
    model.graph.node.extend(ordered)
    onnx.checker.check_model(model, full_check=True)
    return changed


def reject_external_tensors(message):
    """Keep the input digest complete by requiring a self-contained ONNX file."""
    if message.DESCRIPTOR.full_name == 'onnx.TensorProto' and message.data_location == onnx.TensorProto.EXTERNAL:
        raise ValueError('external tensor data is not supported; provide a self-contained ONNX')
    for field, value in message.ListFields():
        if field.message_type is None:
            continue
        if field.is_repeated:
            for child in value:
                reject_external_tensors(child)
        else:
            reject_external_tensors(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--onnx', type=Path, required=True, help='input Q/DQ ONNX, never modified')
    parser.add_argument('--output', type=Path, required=True, help='new rewritten ONNX')
    parser.add_argument('--report', type=Path, required=True, help='new JSON transformation report')
    parser.add_argument('--expected-count', type=int, help='fail if the number of changed chains differs')
    parser.add_argument('--expected-input-sha256', help='fail unless the input file has this digest')
    parser.add_argument('--expected-output-sha256', help='fail unless serialized output has this digest')
    args = parser.parse_args()
    if len({p.resolve() for p in (args.onnx, args.output, args.report)}) != 3:
        parser.error('input, output, and report paths must be distinct')
    if os.path.lexists(args.output) or os.path.lexists(args.report):
        parser.error('output and report paths must not already exist')
    input_hash = sha256_bytes(args.onnx.read_bytes())
    if args.expected_input_sha256 and input_hash != args.expected_input_sha256.lower():
        raise ValueError('input SHA256 mismatch')
    model = onnx.load(args.onnx, load_external_data=False)
    reject_external_tensors(model)
    changed = rewrite(model)
    if args.expected_count is not None and len(changed) != args.expected_count:
        raise ValueError(f'expected {args.expected_count} changes, got {len(changed)}')
    encoded = model.SerializeToString()
    output_hash = sha256_bytes(encoded)
    if args.expected_output_sha256 and output_hash != args.expected_output_sha256.lower():
        raise ValueError('output SHA256 mismatch')
    report = {'input_sha256': input_hash, 'output_sha256': output_hash,
              'rewritten_count': len(changed), 'rewritten_relu_nodes': changed,
              'assumption': 'finite activations; scalar positive float32 scale and scalar zero signed int8 Q/DQ with shared parameters',
              'validation': 'opset 17, no nested graphs or functions, FP32 inferred activations, ONNX graph checker passed before and after; engine logits, accuracy and latency must be measured independently'}
    # Exclusive creation avoids silently replacing existing artifacts.
    output_created = report_created = False
    try:
        with args.output.open('xb') as f:
            output_created = True
            f.write(encoded)
        with args.report.open('x') as f:
            report_created = True
            json.dump(report, f, indent=2)
            f.write('\n')
    except BaseException:
        if output_created:
            args.output.unlink(missing_ok=True)
        if report_created:
            args.report.unlink(missing_ok=True)
        raise
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
