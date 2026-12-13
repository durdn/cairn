"""Materialize the pinned Basalt tree plus Cairn outside both repositories."""
import argparse
from pathlib import Path
import subprocess
import tempfile

BASE = "ac31618ac8fc29d6203b51125f968e45a4c79173"
HERE = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Keep the integration points small and fail if any upstream anchor changes.
INSERTS = {
    "include/basalt/model/adapter.hpp": [
        ("#pragma once", '#pragma once\n#include "basalt/model/cairn.hpp"'),
        ("    virtual ~ModelSession() = default;", """    virtual ~ModelSession() = default;
    virtual Result cairn_ready() { return {Status::Refused, "no cache editor"}; }
    virtual Result cairn_move(const cairn::Plan&, int64_t) { return {Status::Refused, "no cache editor"}; }"""),
    ],
    "src/models/qwen4exp/serve/session.hpp": [
        ("    int slot() const", """    basalt::model::Result cairn_ready() override;
    basalt::model::Result cairn_move(const basalt::model::cairn::Plan&, int64_t) override;
    int slot() const"""),
    ],
    "src/program/serve/state.hpp": [
        ("    bool live_ok{};", "    bool live_ok{};\n    int64_t cairn_revision = -1;"),
    ],
    "src/program/serve/commands.cpp": [
        ("    // the slots: BSTOP", '    #include "cairn.inc"\n    // the slots: BSTOP'),
    ],
    "src/program/serve/session_park.cpp": [
        ("bool SessionRuntime::park_idle_engine(std::string&) {",
         "bool SessionRuntime::park_idle_engine(std::string&) {\n    if (cairn_revision >= 0) return false;"),
    ],
    "src/program/serve/request_parse.cpp": [
        ("    n = (int64_t) ids.size();", """    if (runtime_.cairn_revision >= 0)
        ids.insert(ids.begin(), runtime_.live.begin(), runtime_.live.end());
    n = (int64_t) ids.size();"""),
    ],
    "src/program/serve/request_restore.cpp": [
        ("    if (resume == 0) {\n        if (!session_reset())", r"""    if (runtime_.cairn_revision >= 0 && !runtime_.live.empty() &&
        (!from_live || resume != (int64_t) runtime_.live.size())) {
        std::printf("ERR CAIRN lost live prefix\n");
        return Flow::error;
    }
    if (resume == 0) {
        if (!session_reset())"""),
    ],
    "src/program/serve/request_finish.cpp": [
        ('    if (!ram_out) std::printf("DONE ', r"""    if (!ram_out && runtime_.cairn_revision >= 0)
        std::printf("CAIRN %lld %zu\n", (long long) ++runtime_.cairn_revision, runtime_.live.size());
    if (!ram_out) std::printf("DONE """),
    ],
    "src/models/qwen4exp/qwen4exp.cmake": [
        ("  src/models/qwen4exp/kernels/kv_q8.cu",
         "  src/models/qwen4exp/kernels/cairn.cu\n  src/models/qwen4exp/kernels/kv_q8.cu"),
    ],
    "cmake/model_libs.cmake": [
        ("  src/models/qwen4exp/serve/session.cpp",
         "  src/models/qwen4exp/serve/cairn.cpp\n  src/models/qwen4exp/serve/session.cpp"),
    ],
}
FILES = {
    "cairn.hpp": "include/basalt/model/cairn.hpp",
    "commands.inc": "src/program/serve/cairn.inc",
    "pages.hpp": "include/basalt/models/qwen4exp/kernels/cairn.hpp",
    "pages.cu": "src/models/qwen4exp/kernels/cairn.cu",
    "session.cpp": "src/models/qwen4exp/serve/cairn.cpp",
}


def run(args, **kwargs):
    return subprocess.run(args, creationflags=NO_WINDOW, check=True, **kwargs)


def overlay(root):
    for name, changes in INSERTS.items():
        path = root / name
        source = path.read_text(encoding="utf-8")
        for old, new in changes:
            if source.count(old) != 1:
                raise ValueError(f"{name} expected one anchor {old!r}")
            source = source.replace(old, new)
        path.write_text(source, encoding="utf-8", newline="\n")
    for src, dst in FILES.items():
        target = root / dst
        with target.open("xb") as file:
            file.write((HERE / "engine" / src).read_bytes())


def prepare(basalt, root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryFile() as archive:
        run(["git", "-C", basalt, "archive", "--format=tar", BASE], stdout=archive)
        archive.seek(0)
        run(["tar", "-xf", "-", "-C", root], stdin=archive)
    overlay(root)
    print(f"Prepared {root} from Basalt {BASE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basalt", type=Path, help="Local Git repository containing the pinned commit")
    parser.add_argument("output", type=Path, help="New directory for an isolated, disposable build")
    args = parser.parse_args()
    prepare(args.basalt, args.output)
