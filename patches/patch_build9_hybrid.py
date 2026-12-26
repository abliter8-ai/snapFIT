#!/usr/bin/env python3
"""Patch a snapFIT llama.cpp build tree (build9) to integrate snapfit_npu.{h,cpp} idempotently."""
from pathlib import Path
import shutil

ROOT = Path.home() / "ip609-build.6BtgjA"


def replace_once(path: Path, old: str, new: str, marker: str) -> bool:
    txt = path.read_text(encoding="utf-8")
    if marker in txt:
        print(f"SKIP (already patched): {path}")
        return False
    count = txt.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path} for anchor, got {count}:\n{old}")
    path.write_text(txt.replace(old, new, 1), encoding="utf-8")
    print(f"PATCHED: {path}")
    return True


def main() -> None:
    cpu_dir = ROOT / "ggml/src/ggml-cpu"
    for fname in ("snapfit_npu.h", "snapfit_npu.cpp"):
        src = ROOT / fname
        dst = cpu_dir / fname
        if src.exists():
            shutil.copy2(src, dst)
            print(f"COPIED: {src} -> {dst}")
        elif not dst.exists():
            raise FileNotFoundError(f"Missing {src} and {dst}")

    cmake_path = cpu_dir / "CMakeLists.txt"
    replace_once(
        cmake_path,
        "        ggml-cpu/ggml_fitq2_arm_i8mm.cpp\n        ggml-cpu/ggml_fitq2_arm_i8mm.h\n",
        "        ggml-cpu/ggml_fitq2_arm_i8mm.cpp\n        ggml-cpu/ggml_fitq2_arm_i8mm.h\n"
        "        ggml-cpu/snapfit_npu.cpp\n        ggml-cpu/snapfit_npu.h\n",
        "ggml-cpu/snapfit_npu.cpp",
    )

    ggml_cpu_c = cpu_dir / "ggml-cpu.c"
    replace_once(
        ggml_cpu_c,
        'extern bool ggml_fitq2_compute_custom(const struct ggml_compute_params *, struct ggml_tensor *);',
        'extern bool ggml_fitq2_compute_custom(const struct ggml_compute_params *, struct ggml_tensor *);\n'
        '#include "snapfit_npu.h"',
        '#include "snapfit_npu.h"',
    )

    replace_once(
        ggml_cpu_c,
        "void ggml_compute_forward_mul_mat(\n"
        "        const struct ggml_compute_params * params,\n"
        "              struct ggml_tensor * dst) {\n\n"
        "    const struct ggml_tensor * src0 = dst->src[0];",
        "void ggml_compute_forward_mul_mat(\n"
        "        const struct ggml_compute_params * params,\n"
        "              struct ggml_tensor * dst) {\n\n"
        "    if (snapfit_npu_try_mul_mat(params, dst)) {\n"
        "        return;\n"
        "    }\n\n"
        "    const struct ggml_tensor * src0 = dst->src[0];",
        "snapfit_npu_try_mul_mat(params, dst)",
    )

    replace_once(
        ggml_cpu_c,
        "enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {\n"
        "    ggml_cpu_init();\n",
        "enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {\n"
        "    ggml_cpu_init();\n"
        "    snapfit_npu_begin_graph(cgraph);\n",
        "snapfit_npu_begin_graph(cgraph);",
    )

    model_cpp = ROOT / "src/llama-model.cpp"
    replace_once(
        model_cpp,
        'extern "C" bool ggml_fitq2_dequant_group128_f32',
        'extern "C" {\n'
        '    bool snapfit_npu_init_model(const char * const * names, struct ggml_tensor * const * tensors, size_t count);\n'
        '    void snapfit_npu_shutdown(void);\n'
        '}\n'
        'extern "C" bool ggml_fitq2_dequant_group128_f32',
        "snapfit_npu_init_model(",
    )

    replace_once(
        model_cpp,
        "llama_model::~llama_model() {\n"
        "    for (auto * lora : loras) {\n"
        "        delete lora;\n"
        "    }\n"
        "}",
        "llama_model::~llama_model() {\n"
        "    snapfit_npu_shutdown();\n"
        "    for (auto * lora : loras) {\n"
        "        delete lora;\n"
        "    }\n"
        "}",
        "snapfit_npu_shutdown();",
    )

    replace_once(
        model_cpp,
        "    load_tensors_hadamard();\n",
        "    load_tensors_hadamard();\n\n"
        "    // snapFIT Hybrid Phase 1: optional Hexagon v73 NPU dense/shared weight offload (SNAPFIT_NPU)\n"
        "    if (std::getenv(\"SNAPFIT_NPU\")) {\n"
        "        std::vector<const char *> npu_names;\n"
        "        std::vector<struct ggml_tensor *> npu_tensors;\n"
        "        npu_names.reserve(tensors_by_name.size());\n"
        "        npu_tensors.reserve(tensors_by_name.size());\n"
        "        for (const auto & kv : tensors_by_name) {\n"
        "            npu_names.push_back(kv.first.c_str());\n"
        "            npu_tensors.push_back(kv.second);\n"
        "        }\n"
        "        snapfit_npu_init_model(npu_names.data(), npu_tensors.data(), npu_names.size());\n"
        "    }\n",
        "snapfit_npu_init_model(npu_names.data()",
    )


if __name__ == "__main__":
    main()
