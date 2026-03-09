#!/bin/bash
# ============================================================================
# API-based Model Evaluation Script
# 
# This script evaluates models using external APIs (OpenAI, DeepInfra, etc.)
# without requiring local model deployment.
# 
# Key Features:
# - Supports different APIs for evaluation and judging
# - No need for vLLM or local GPU resources
# - Flexible configuration via environment variables
# ============================================================================

set -eu  # Exit on error and undefined variable

# ============================================================================
# Configuration Section
# ============================================================================

# ===== Evaluation Model API (for model inference) =====
# These are used for the model being evaluated
EVAL_API_KEY="${EVAL_API_KEY:-}"           # API key for evaluation model
EVAL_API_BASE="${EVAL_API_BASE:-}"        # API base URL for evaluation model
EVAL_MODEL_NAME="${EVAL_MODEL_NAME:-gpt-4o}"  # Model name/version

# ===== Judge Model API (for LLM-as-a-judge evaluation) =====
# These are used for LLM-as-a-judge in benchmarks like phyx_mini, seephys
# If not set, will fall back to EVAL_API_KEY and EVAL_API_BASE
JUDGE_API_KEY="${JUDGE_API_KEY:-${EVAL_API_KEY}}"
JUDGE_API_BASE="${JUDGE_API_BASE:-${EVAL_API_BASE}}"

# ===== Evaluation Configuration =====
TASKS="${TASKS:-olympiadbench_physics_no_proof_all,phyx_mini,seephys}"
BATCH_SIZE="${BATCH_SIZE:-128}"
OUTPUT_PATH="${OUTPUT_PATH:-./logs}"
CACHE_PATH="${CACHE_PATH:-./cache}"
VERBOSITY="${VERBOSITY:-INFO}"

# ===== Model Arguments =====
# Additional model arguments (comma-separated key=value pairs)
# Available keys for local_api_compatible:
#   - model_version: Model name/version (required)
#   - base_url: API base URL (required)
#   - api_key: API key (optional, can use env var)
#   - timeout: Request timeout in seconds (default: 10)
#   - max_retries: Maximum retry attempts (default: 3)
#   - max_size_in_mb: Max image size in MB (default: 1)
#   - batch_size: Batch size for requests (default: 64)
ADDITIONAL_MODEL_ARGS="${ADDITIONAL_MODEL_ARGS:-}"

# ============================================================================
# Helper Functions
# ============================================================================

print_header() {
    echo "================================================================================"
    echo "$1"
    echo "================================================================================"
}

print_config() {
    print_header "Configuration"
    echo "Evaluation Model:"
    echo "  Name: $EVAL_MODEL_NAME"
    echo "  API Base: ${EVAL_API_BASE:-<not set>}"
    echo "  API Key: ${EVAL_API_KEY:+<set>}"
    echo ""
    echo "Judge Model (for LLM-as-a-judge):"
    echo "  API Base: ${JUDGE_API_BASE:-<not set>}"
    echo "  API Key: ${JUDGE_API_KEY:+<set>}"
    echo ""
    echo "Evaluation Settings:"
    echo "  Tasks: $TASKS"
    echo "  Batch Size: $BATCH_SIZE"
    echo "  Output Path: $OUTPUT_PATH"
    echo "  Cache Path: $CACHE_PATH"
}

validate_config() {
    local errors=0
    
    if [ -z "$EVAL_API_BASE" ]; then
        echo "Error: EVAL_API_BASE is not set"
        errors=$((errors + 1))
    fi
    
    if [ -z "$EVAL_API_KEY" ]; then
        echo "Error: EVAL_API_KEY is not set"
        errors=$((errors + 1))
    fi
    
    # Check if tasks require judge API
    if echo "$TASKS" | grep -qE "(phyx_mini|seephys|hipho)"; then
        if [ -z "$JUDGE_API_BASE" ] || [ -z "$JUDGE_API_KEY" ]; then
            echo "Warning: Tasks require LLM-as-a-judge, but JUDGE_API_BASE or JUDGE_API_KEY is not set"
            echo "         Will use evaluation API credentials for judging"
        fi
    fi
    
    if [ $errors -gt 0 ]; then
        echo ""
        echo "Please set the required environment variables:"
        echo "  export EVAL_API_KEY='your-api-key'"
        echo "  export EVAL_API_BASE='https://api.openai.com/v1'"
        exit 1
    fi
}

build_model_args() {
    local args="model_version=${EVAL_MODEL_NAME},base_url=${EVAL_API_BASE}"
    
    # Add API key if provided (optional, can also use env var)
    if [ -n "$EVAL_API_KEY" ]; then
        args="${args},api_key=${EVAL_API_KEY}"
    fi
    
    # Add additional model arguments if provided
    if [ -n "$ADDITIONAL_MODEL_ARGS" ]; then
        args="${args},${ADDITIONAL_MODEL_ARGS}"
    fi
    
    echo "$args"
}

run_evaluation() {
    print_header "Running Evaluation"
    
    # Set judge API environment variables
    # These will be used by benchmark evaluators (seephys, phyx, etc.)
    export OPENAI_API_KEY="$JUDGE_API_KEY"
    export OPENAI_API_BASE="$JUDGE_API_BASE"
    
    # Build model arguments
    local model_args=$(build_model_args)
    
    echo "Model Arguments: $model_args"
    echo ""
    
    # Run evaluation
    python3 -m lmms_eval \
        --model local_api_compatible \
        --model_args "$model_args" \
        --tasks "$TASKS" \
        --batch_size "$BATCH_SIZE" \
        --log_samples \
        --log_samples_suffix api \
        --output_path "$OUTPUT_PATH" \
        --cache_requests true \
        --use_cache "$CACHE_PATH" \
        --verbosity "$VERBOSITY"
    
    echo ""
    echo "✓ Evaluation completed"
    echo "Results saved to: $OUTPUT_PATH"
}

# ============================================================================
# Main Execution
# ============================================================================

main() {
    print_header "API-based Model Evaluation"
    
    print_config
    echo ""
    
    validate_config
    echo ""
    
    run_evaluation
    
    print_header "Evaluation Complete"
}

# Execute main function
main "$@"

