#!/bin/bash
# PreToolUse hook: blocks destructive git commands from Claude's Bash and PowerShell tools.
# Exit code 2 blocks the tool call and shows the stderr message to Claude.

INPUT=$(cat)

# Extract .tool_input.command with node (jq isn't installed here).
COMMAND=$(printf '%s' "$INPUT" | node -e "let s='';process.stdin.on('data',d=>s+=d).on('end',()=>{try{process.stdout.write(String(JSON.parse(s).tool_input.command||''))}catch(e){}})" 2>/dev/null)

# If parsing failed, fall back to scanning the raw input so the check fails closed.
if [ -z "$COMMAND" ]; then
  COMMAND="$INPUT"
fi

DANGEROUS_PATTERNS=(
  "git push.*(--force|[[:space:]]-f([[:space:]]|$)|[[:space:]]\+[^[:space:]])"
  "git reset --hard"
  "git clean -f"
  "git branch -D"
  "git checkout( --)? \.([[:space:];&|]|$)"
  "git restore( --)? \.([[:space:];&|]|$)"
  "reset --hard"
)

for pattern in "${DANGEROUS_PATTERNS[@]}"; do
  if printf '%s' "$COMMAND" | grep -qE "$pattern"; then
    echo "BLOCKED: '$COMMAND' matches dangerous pattern '$pattern'. The user has prevented you from doing this." >&2
    exit 2
  fi
done

exit 0
