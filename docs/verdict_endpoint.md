# Verdict-Nano Endpoint Documentation

Basalt supports single-pass calibrated decision scoring via **`theohmwo/Verdict-Nano`** when started with the Verdict adapter loaded alongside Mistral-5-Nano (`NemoChonk-Nano-95B-A7B-Preview`). It shares the already-loaded base model weights in VRAM and can run concurrently with Base and Derisked chat sessions.

## Server Startup Flag

```bash
--verdict-adapter /path/to/verdict_nano.safetensors
```

## Endpoints

### 1. `POST /v1/verdict` (Native Single-Pass Calibrated Scoring)

Accepts one of three JSON request shapes:

- **Single item:** a JSON object `{ ... }` → returns a single JSON object `{ "id": ..., "choice": ..., "probs": { ... } }`.
- **Batch array:** a JSON array `[ { ... }, ... ]` → returns a JSON array of result objects in the same order.
- **Wrapped batch:** `{ "items": [ { ... }, ... ] }` (optional top-level `"model"`) → returns a JSON array of result objects in the same order.

Batch size limits: **1 to 500 questions** per request.

#### Request Fields (per question item)

| Field | Type | Required | Default | Description |
| :--- | :--- | :---: | :---: | :--- |
| `id` | `string \| number` | No | Item index (`"0"`, `"1"`, ...) | Echoed back as a string in the response. Must be unique within a batch. |
| `type` | `string` | No | `"choice"` | One of `"choice"`, `"noul"`, or `"score"`. |
| `evidence` | `string \| object \| array` | **Yes** | — | Context to evaluate. Non-strings are serialized with `json.dumps(..., ensure_ascii=False)`. |
| `question` | `string` | **Yes** | — | Non-empty question or instruction text. |
| `choices` | `object \| array` | For `choice` / `score` | `noul` defaults to `{"true": "True", "false": "False"}` | Option definitions (see table below). |
| `copies` | `integer` (`1`–`3`) | No | `3` | Rereading copies. Automatically backs off (`3 → 2 → 1`) to stay under the 8,192-token limit. |
| `model` | `string` | No | Auto-select | Optional top-level field (single or wrapped batch) to route to a specific loaded model; otherwise picks the loaded model with `--verdict-adapter`. |

#### `choices` Format & Output Keys by Question `type`

| `type` | `choices` Input Schema | Allowed Count (per question) | Output Keys in `probs` | `choice` Selection | Temperature |
| :--- | :--- | :---: | :--- | :--- | :---: |
| `"choice"` | Dict `{ "label": "description", ... }` | **2–7** | Same keys as `choices` | Argmax (alphabetical tie-break) | `1.6615` |
| `"noul"` | Optional dict `{"true": "...", "false": "..."}` | **2** (fixed) | `"yes"`, `"no"` | `"yes"` if `probs["yes"] >= 0.5` else `"no"` | `1.6328` |
| `"score"` | List `["level 0 desc", "level 1 desc", ...]` | **2–7** | `"0"`, `"1"`, ... | Argmax (alphabetical tie-break) | `1.5372` |

#### Response Shape

**Single item:**
```json
{
  "id": "ticket-42",
  "choice": "billing",
  "probs": {
    "billing": 0.9942,
    "technical": 0.0041,
    "sales": 0.0017
  }
}
```

**Batch (`[...]` or `{"items": [...]}`):**
```json
[
  { "id": "q1", "choice": "billing", "probs": { "billing": 0.99, "technical": 0.01 } },
  { "id": "q2", "choice": "yes", "probs": { "yes": 0.97, "no": 0.03 } }
]
```

#### Examples

**`choice` (single):**
```bash
curl -sS https://localllm.remotebandits.com/v1/verdict \
  -H "Content-Type: application/json" \
  -d '{
    "id": "route-1",
    "type": "choice",
    "evidence": "I was charged twice for invoice #4481.",
    "question": "Which team should handle this ticket?",
    "choices": {
      "billing": "Payments, invoices, and refunds",
      "technical": "Bugs and product issues",
      "sales": "Pricing and upgrades"
    }
  }'
```

**`noul` (yes/no, using default criteria):**
```bash
curl -sS https://localllm.remotebandits.com/v1/verdict \
  -H "Content-Type: application/json" \
  -d '{
    "id": "urgent-1",
    "type": "noul",
    "evidence": "All checkout requests are returning HTTP 500.",
    "question": "Does this require immediate incident triage?"
  }'
```

**`score` (ordered rubric):**
```bash
curl -sS https://localllm.remotebandits.com/v1/verdict \
  -H "Content-Type: application/json" \
  -d '{
    "id": "sev-1",
    "type": "score",
    "evidence": "CSS border misaligned on settings footer.",
    "question": "Rate the severity of this bug.",
    "choices": [
      "Cosmetic / trivial",
      "Minor functional issue",
      "Major degradation",
      "Complete outage"
    ]
  }'
```

**Batch (`{"items": [...]}`):**
```bash
curl -sS https://localllm.remotebandits.com/v1/verdict \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "id": "route",
        "type": "choice",
        "evidence": "Customer wants to downgrade next month.",
        "question": "Which queue applies?",
        "choices": {
          "billing": "Plan changes and invoices",
          "support": "Technical troubleshooting"
        }
      },
      {
        "id": "churn_risk",
        "type": "noul",
        "evidence": "Customer wants to downgrade next month.",
        "question": "Is there cancellation or downgrade intent?",
        "choices": {
          "true": "Customer intends to downgrade or cancel",
          "false": "No downgrade or cancellation intent"
        }
      }
    ]
  }'
```

#### Error Handling

- **`400 invalid_request_error`**:
  - Server not started with `--verdict-adapter FILE`.
  - Invalid `type`, missing `evidence` / `question` / `choices`, empty descriptions, duplicate `id`, or `copies` outside `1..3`.
  - Fewer than 2 or more than 7 options/levels for `choice` or `score`.
  - Batch size outside `1..500`.
  - Rendered prompt exceeds 8,191 tokens even at `copies=1`.
- **`404`**: Unknown `model` name (when multi-model routing is active).

---

### 2. OpenAI Model Alias (`model: "Verdict-Nano"`)

You can also invoke the adapter through standard OpenAI-compatible endpoints by passing `"model": "Verdict-Nano"` (or setting `"verdict": true` in the request body):

- `POST /v1/chat/completions`
- `POST /v1/responses`

Behavior:
- Activates the Verdict adapter for that request and forces `derisked = false` (DWM disabled).
- Applies Verdict-Nano's logit mask (`-1e30` outside the trained option letters `A`–`G`).
- Intended for single-token / logprobs workflows; use `POST /v1/verdict` for prompt formatting, rereading backoff, and calibrated probabilities.

---

## Limits & Notes

- **2–7 options/levels per question** (independent across questions in a batch—you can mix e.g. a 7-choice question, a 7-level score, and multiple `noul` checks in one batch call).
- **8,191-token input limit** per question (`MAX_INPUT_TOKENS = 8192`).
- **Text / JSON only** on `/v1/verdict` (Verdict-Nano was trained and calibrated text-only; `/v1/verdict` does not accept images).
- **Concurrent execution:** Multiple questions in a `/v1/verdict` batch execute concurrently across available batch slots, and Verdict requests coexist with concurrent Base and Derisked chat requests on the same loaded weights.
- **Standardized routes:** `/v1/systemone` and `/v1/decisions` are not yet exposed.
