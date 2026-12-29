"""Makes models/sky.onnx, and models/u2netp.onnx, models/migan.onnx and models/realesr-general-x4v3.onnx in half precision.

    python tools/build_small_models.py <u2netp.onnx> <skysegsmall_sim-opt-fp16.bin> <migan_pipeline_v2.onnx> <realesr-general-x4v3.onnx>

The sky finder (MIT, xiongzhu666) is a U²-Netp that was only published for another library, ncnn. Its layers are the same
as those of the subject finder, so its weights go into a copy of that network.
"""
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MODELS = Path(__file__).parents[1] / "raw_developer" / "models"
HALF = 0x01306B47                # ncnn: "half precision numbers follow"


def shrink(model: onnx.ModelProto) -> onnx.ModelProto:
    g = model.graph
    casts = []
    for t in g.initializer:
        if t.data_type == TensorProto.FLOAT:
            name, half = t.name, numpy_helper.to_array(t).astype(np.float16)
            t.CopyFrom(numpy_helper.from_array(half, name + "_half"))
            casts.append(helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT))
    nodes = [*casts, *g.node]
    del g.node[:]
    g.node.extend(nodes)
    names = {t.name for t in g.initializer}
    inputs = [i for i in g.input if i.name not in names and i.name + "_half" not in names]
    del g.input[:]
    g.input.extend(inputs)
    del g.output[1:]                                     # only the finished map is used
    onnx.checker.check_model(model)
    return model


subject, sky = onnx.load(sys.argv[1]), onnx.load(sys.argv[1])
data, at = Path(sys.argv[2]).read_bytes(), 0
weights = {t.name: t for t in sky.graph.initializer}
for node in (n for n in sky.graph.node if n.op_type == "Conv"):
    weight, bias = (weights[i] for i in node.input[1:])
    assert struct.unpack_from("<I", data, at)[0] == HALF
    n = int(np.prod(weight.dims))
    values = np.frombuffer(data, np.float16, n, at + 4).reshape(weight.dims)
    at += 4 + (2 * n + 3) // 4 * 4
    offsets = np.frombuffer(data, np.float32, bias.dims[0], at)
    at += offsets.nbytes
    weight.CopyFrom(numpy_helper.from_array(values.astype(np.float32), weight.name))
    bias.CopyFrom(numpy_helper.from_array(offsets.copy(), bias.name))
assert at == len(data)
for name, model in (("u2netp.onnx", subject), ("sky.onnx", sky), ("migan.onnx", onnx.load(sys.argv[3])),
                    ("realesr-general-x4v3.onnx", onnx.load(sys.argv[4]))):
    onnx.save(shrink(model), MODELS / name)
    print(name, (MODELS / name).stat().st_size)
