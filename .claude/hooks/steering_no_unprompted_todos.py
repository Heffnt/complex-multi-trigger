"""PreToolUse gate: block Write/Edit under dev/todo/ — the AGENTS.md standing order "Durable debt
goes in `vqc/ledger.yaml`, never a `dev/todo` doc or standalone plan" (Tom preference).

The hook-channel descent of that correction (D14; filed in the since-deleted steering registry as
`no-unprompted-todos`): never write dev/todo (or standalone plan) docs unless Tom explicitly asks;
plans are presented inline; durable debt goes in vqc/ledger.yaml. Deterministic interception (channel ladder rung 3, D14).
"""
import json
import sys


def main() -> int:
    try:
        data = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0  # malformed input: never block on our own parse failure
    path = str(data.get("tool_input", {}).get("file_path", "")).replace("\\", "/")
    if "/dev/todo/" in f"/{path}":
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "[steering: no-unprompted-todos] Never write dev/todo (or standalone "
                            "plan) docs unless Tom explicitly asked in this session. Present the "
                            "plan inline in conversation; durable debt goes in vqc/ledger.yaml. "
                            "If Tom DID ask for this doc, ask him to approve the write."
                        ),
                    }
                }
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
