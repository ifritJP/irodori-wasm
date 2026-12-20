"""Irodori-TTS-v5-Small の GGUF を土台に、DiT だけを PDD 蒸留版の重みへ差し替えた GGUF を作る。

usage: PYTHONPATH=<llama.cpp>/gguf-py python tools/pdd_to_gguf.py BASE.gguf PDD.safetensors OUT.gguf STEPS [--check]

PDD は DiT だけを蒸留し、エンコーダ・duration predictor・codec は元モデルのままなので、
それ以外のテンソルとメタは BASE からそのまま複製する。各 DiT テンソルの型は BASE の型に合わせる
(Q8_0 なら再量子化)。out_proj は [STEPS*32, 1280] に広がる。
--check では差し替え前後の相関を表示し、名前の対応が正しいことを確かめる。
"""
import sys

import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q, GGUFValueType as V
from safetensors import safe_open


def mapping(num_layers):
    m = {f"dit.cond.{i}": f"cond_module.{l}.weight" for i, l in enumerate((0, 2, 4))}
    m.update({"dit.in_proj.weight": "in_proj.weight", "dit.in_proj.bias": "in_proj.bias",
              "dit.out_norm": "out_norm.weight", "dit.out_proj.weight": "out_proj.weight", "dit.out_proj.bias": "out_proj.bias"})
    kv = {"text": "text", "speaker": "speaker", "caption": "voice", "style": "style", "prefix": "latent"}
    for i in range(num_layers):
        a, o = f"blocks.{i}.", f"dit.blk.{i}."
        for x in "qkvo":
            m[o + f"attn_{x}"] = a + f"attention.w{x}.weight"
        m[o + "attn_gate"] = a + "attention.gate.weight"
        for x in "kv":
            for g, s in kv.items():
                m[o + f"attn_{x}_{g}"] = a + f"attention.w{x}_{s}.weight"
        m[o + "q_norm"] = a + "attention.q_norm.weight"
        m[o + "k_norm"] = a + "attention.k_norm.weight"
        m[o + "ffn_gate"] = a + "mlp.w1.weight"
        m[o + "ffn_up"] = a + "mlp.w3.weight"
        m[o + "ffn_down"] = a + "mlp.w2.weight"
        for ada, name in (("attention_adaln", "attn_ada"), ("mlp_adaln", "ffn_ada")):
            for part in ("shift", "scale", "gate"):
                m[o + f"{name}.{part}.down"] = a + f"{ada}.{part}_down.weight"
                m[o + f"{name}.{part}.up.weight"] = a + f"{ada}.{part}_up.weight"
                m[o + f"{name}.{part}.up.bias"] = a + f"{ada}.{part}_up.bias"
    return m


def dequant(t):
    if t.tensor_type in (Q.F32, Q.F16):
        return np.asarray(t.data, dtype=np.float32)
    return gguf.quants.dequantize(t.data, t.tensor_type)


def main():
    base, st_path, out_path, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    check = "--check" in sys.argv
    r = gguf.GGUFReader(base)
    layers = int(r.fields["irodori-tts.dit.num_layers"].contents())
    m = mapping(layers)
    dit_names = [t.name for t in r.tensors if t.name.startswith("dit.")]
    missing = set(dit_names) ^ set(m)
    assert not missing, missing
    st = safe_open(st_path, "np")
    used = set(m.values())
    unused = [k for k in st.keys() if k.split(".")[0] in ("blocks", "cond_module", "in_proj", "out_proj", "out_norm") and k not in used]
    assert not unused, unused

    if check:
        worst = 1.0
        for t in r.tensors:
            if not t.name.startswith("dit.") or t.name.startswith("dit.out_proj"):
                continue
            a = dequant(t).reshape(-1)
            b = st.get_tensor(m[t.name]).astype(np.float32).reshape(-1)
            c = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float(np.allclose(a, b))
            worst = min(worst, c)
            if c < 0.9:
                print("LOW", t.name, c)
        print("min corr over DiT (excluding out_proj):", worst)
        ob = dequant(next(t for t in r.tensors if t.name == "dit.out_proj.weight"))
        op = st.get_tensor("out_proj.weight").astype(np.float32)
        for h in range(steps):
            print(f"out_proj head {h} corr with base:", float(np.corrcoef(ob.reshape(-1), op[h * 32:(h + 1) * 32].reshape(-1))[0, 1]))
        return

    w = gguf.GGUFWriter(out_path, arch=r.fields["general.architecture"].contents())
    replace = {"irodori-tts.flow": ("pdd", V.STRING), "irodori-tts.sampler.default_steps": (steps, V.UINT32),
               "general.name": (f"Irodori-TTS v5 Small PDD {steps}step", V.STRING),
               "general.finetune": (f"PDD-{steps}step", V.STRING)}
    for f in r.fields.values():
        if f.name == "general.architecture" or f.name.startswith("GGUF."):
            continue
        if f.name.startswith("irodori-tts.sampler.") and f.name != "irodori-tts.sampler.default_steps":
            continue  # RF のガイダンス既定値は PDD では使わない
        vt = f.types[0]
        sub = f.types[-1] if vt == V.ARRAY else None
        if f.name in replace:
            v, vt = replace.pop(f.name)
            w.add_key_value(f.name, v, vt)
        else:
            w.add_key_value(f.name, f.contents(), vt, sub_type=sub)
    for k, (v, vt) in replace.items():
        w.add_key_value(k, v, vt)
    w.add_key_value("irodori-tts.pdd.steps", steps, V.UINT32)
    # irodori-cpu 0.2.0 / speech.cpp read the cosine grid's intervals from here.
    w.add_key_value("irodori-tts.sampler.pdd_intervals", 128, V.UINT32)
    w.add_key_value("irodori-tts.pdd.source", f"dena-ai/Irodori-TTS-v5-Small-PDD-{steps}step (MIT)", V.STRING)

    data = {}
    for t in r.tensors:
        if t.name.startswith("dit."):
            x = st.get_tensor(m[t.name]).astype(np.float32)
            if t.tensor_type == Q.F32:
                arr = x
            elif t.tensor_type == Q.F16:
                arr = x.astype(np.float16)
            else:
                arr = gguf.quants.quantize(x, t.tensor_type)
            data[t.name] = (arr, t.tensor_type, x.shape)
        else:
            data[t.name] = (t.data, t.tensor_type, None)
    for name, (arr, tt, _) in data.items():
        w.add_tensor_info(name, arr.shape, arr.dtype, arr.nbytes, tt)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for name, (arr, _, _) in data.items():
        w.write_tensor_data(arr)
    w.close()
    print("wrote", out_path)


if __name__ == "__main__":
    main()
