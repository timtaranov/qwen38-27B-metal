#!/usr/bin/env python3
"""Extract the codebooks of the GGUF IQ3_S / IQ4 weight formats from a llama.cpp checkout into
src/quant_tables.h. These tables are part of the file format definition (ggml/src/ggml-common.h,
MIT licence); nothing else of ggml is used.   usage: tools/gen_quant_tables.py ../llama.cpp src/quant_tables.h"""
import re, sys
src = open(sys.argv[1] + "/ggml/src/ggml-common.h").read()
def table(ty, name):
    m = re.search(r"GGML_TABLE_BEGIN\(\s*%s\s*,\s*%s\s*,\s*(\w+)\s*\)(.*?)GGML_TABLE_END\(\)" % (ty, name), src, re.S)
    if not m: sys.exit("table %s not found" % name)
    return [v.strip() for v in re.sub(r"//.*", "", m.group(2)).replace("\n", " ").split(",") if v.strip()]
grid, kv = table("uint32_t", "iq3s_grid"), table("int8_t", "kvalues_iq4nl")
out = ["// GGUF weight-format codebook of IQ3_S, extracted from ggml-common.h (MIT licence) - do not edit",
       "#pragma once", "#include <cstdint>", "namespace qt {", "static const uint32_t iq3s_grid[%d] = {" % len(grid)]
for i in range(0, len(grid), 8): out.append("    " + ", ".join(grid[i:i + 8]) + ",")
out += ["};", "static const int8_t kvalues_iq4nl[16] = {%s};" % ", ".join(kv), "}  // namespace qt"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
