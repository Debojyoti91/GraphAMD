
# ================================================================
# MODULE 29G — CORRECTED NOTEBOOK RESUMPTION
#
# Recover the original benchmark cell using AST inspection.
# Preserve all architecture and checkpoint integrity checks.
# No retraining or modification of original files.
# ================================================================

import ast
import json
import torch

# ================================================================
# 1. VERIFY EXISTING SESSION
# ================================================================

required = [
    "instantiate_cvae_verified",
    "m25",
    "model_module",
    "cvae_checkpoint",
    "paths",
    "frozen",
    "DEVICE",
    "OUT",
    "ORIGINAL_ARCHITECTURE_SHA256",
    "ORIGINAL_MODEL_SOURCE_SHA256",
    "ORIGINAL_CHECKPOINT_SHA256",
]

missing = [
    name for name in required
    if name not in globals()
]

assert not missing, (
    f"Missing session variables: {missing}. "
    "The previous compatibility correction must be executed first."
)

assert torch.cuda.is_available()

assert "A100" in torch.cuda.get_device_name(0)

print("=" * 80)
print("MODULE 29G — CORRECTED BENCHMARK RESUMPTION")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)

# ================================================================
# 2. LOCATE THE ACTUAL ORIGINAL BENCHMARK CELL
#
# Inspect executable Python statements rather than
# matching strings contained inside corrective cells.
# ================================================================

ip = get_ipython()

history = list(
    ip.history_manager.input_hist_raw
)

matches = []

for cell_index, cell_source in enumerate(history):

    if not isinstance(cell_source, str):
        continue

    try:

        tree = ast.parse(cell_source)

    except SyntaxError:

        # Ignore cells containing notebook magic commands
        # or other non-Python syntax.

        continue

    for node in tree.body:

        if not isinstance(node, ast.Assign):
            continue

        if not isinstance(node.value, ast.Call):
            continue

        function = node.value.func

        if not isinstance(function, ast.Attribute):
            continue

        if not isinstance(function.value, ast.Name):
            continue

        if function.value.id != "m25":
            continue

        if function.attr != "instantiate_cvae":
            continue

        # Require the actual original assignment:
        #
        # cvae, architecture_hash, cvae_params = (
        #     m25.instantiate_cvae(...)
        # )

        for target in node.targets:

            if not isinstance(target, ast.Tuple):
                continue

            names = [
                item.id
                for item in target.elts
                if isinstance(item, ast.Name)
            ]

            if names != [
                "cvae",
                "architecture_hash",
                "cvae_params",
            ]:

                continue

            # Confirm that this is the complete benchmark,
            # not an isolated model-loading experiment.

            if "# 16. DISPLAY RESULTS" not in cell_source:
                continue

            matches.append({
                "cell_index": cell_index,
                "source": cell_source,
                "resume_line": node.lineno,
            })

assert matches, (
    "Original Module 29G benchmark cell was not found "
    "in the current runtime history."
)

selected = matches[-1]

original_cell = selected["source"]
resume_line = selected["resume_line"]

print("\nOriginal benchmark cell identified.")
print("Notebook input index:", selected["cell_index"])
print("Resume line:", resume_line)
print("Matching benchmark cells:", len(matches))

# ================================================================
# 3. RECOVER THE ORIGINAL CONTINUATION
# ================================================================

remaining_code = "\n".join(
    original_cell.splitlines()[resume_line - 1:]
)

assert remaining_code.count(
    "m25.instantiate_cvae("
) == 1

remaining_code = remaining_code.replace(
    "m25.instantiate_cvae(",
    "instantiate_cvae_verified(",
    1,
)

# ================================================================
# 4. PRESERVE COMPATIBILITY AUDIT IN BENCHMARK MANIFEST
# ================================================================

manifest_marker = (
    'MANIFEST_PATH = OUT / "LOCKED_CONFIG.json"'
)

assert manifest_marker in remaining_code

verification_record = '''
manifest["cvae_architecture_verification"] = {
    "historical_architecture_sha256":
        ORIGINAL_ARCHITECTURE_SHA256,
    "source_sha256":
        ORIGINAL_MODEL_SOURCE_SHA256,
    "checkpoint_sha256":
        ORIGINAL_CHECKPOINT_SHA256,
    "strict_tensor_equality": True,
    "runtime_representation_compatibility_verified": True,
}

'''

remaining_code = remaining_code.replace(
    manifest_marker,
    verification_record + manifest_marker,
    1,
)

# ================================================================
# 5. VALIDATE RECOVERED CODE BEFORE EXECUTION
# ================================================================

continuation_tree = ast.parse(remaining_code)

first_statement = continuation_tree.body[0]

assert isinstance(first_statement, ast.Assign)

assert isinstance(first_statement.value, ast.Call)

assert isinstance(
    first_statement.value.func,
    ast.Name,
)

assert (
    first_statement.value.func.id
    == "instantiate_cvae_verified"
)

compiled = compile(
    remaining_code,
    "<Module29G_verified_continuation>",
    "exec",
)

print("\nRecovered continuation syntax: PASS")
print("Verified architecture loader substitution: PASS")

print("\nRecovered opening instructions:")

print(
    "\n".join(
        remaining_code.splitlines()[:12]
    )
)

# Save recovered continuation for reproducibility
# and to avoid another notebook-history lookup.

continuation_path = (
    OUT / "VERIFIED_BENCHMARK_CONTINUATION.py"
)

continuation_path.write_text(
    remaining_code
)

print("\nContinuation saved:", continuation_path)

# ================================================================
# 6. RESUME THE ORIGINAL BENCHMARK
#
# The verified loader must still pass:
# - original source checksum
# - original checkpoint checksum
# - historical architecture reconstruction
# - parameter count
# - strict state-dictionary loading
# - exact tensor equality
# ================================================================

print("\n" + "=" * 80)
print("RESUMING MATCHED A100 SCALING BENCHMARK")
print("=" * 80)

exec(
    compiled,
    globals(),
)
