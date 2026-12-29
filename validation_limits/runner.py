"""Worker state is initialized once per process."""

from functools import cache

from inputs import direction, extract
from physics import direct, matched, neural


@cache
def adapter(path: str):
    from hep_olll.nnAdapter import NNAdapter

    return NNAdapter(
        path, session_options=dict(intra_op_num_threads=1, inter_op_num_threads=1)
    )


def calculate(job: tuple) -> dict:
    b, point, c, native = job
    full, signal = extract(b, point)
    centers, slopes = direction(signal, c)
    result = {"errors": {}}
    for kind, run in {
        "onnx": lambda: neural(adapter(c["onnx"]), centers, slopes, c),
        "matched": lambda: direct(matched(b, signal, c), native),
        "original": lambda: direct(full, native),
    }.items():
        try:
            result[kind] = run()
        except Exception as error:
            result["errors"][kind] = repr(error)
    return result
