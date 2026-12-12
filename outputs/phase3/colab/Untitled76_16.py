# Continue Module 29G from existing saved batches.

RUN_TO_BUDGET = 2500

continuation_path = (
    OUT / "VERIFIED_BENCHMARK_CONTINUATION.py"
)

assert continuation_path.is_file()

exec(
    compile(
        continuation_path.read_text(),
        str(continuation_path),
        "exec",
    ),
    globals(),
)