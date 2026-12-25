# Economist Curator — Technical Specification

> **Status:** Ready for Implementation  
> **Target Stack:** Python 3.12+, `uv`, `pymupdf`, `openai` (AiHubMix & OpenRouter dual channels, real-time API only, switchable via `API_PROVIDER`), `google-genai` (optional Google provider kept intact), `pydantic`, `pytest`  
> **Project Root:** `./` (repository root)

---

## 1. Overview & Goals

**Economist Curator** is a local CLI pipeline that ingests weekly full print-layout PDF issues of *The Economist*, extracts and slices individual editorial articles, evaluates each article via **AiHubMix** or **OpenRouter** (dual OpenAI-compatible channels switchable anytime via `API_PROVIDER` in `.env`, default `"aihubmix"`, real-time Chat Completions API only — no Batch API; optional Google Gemini backend kept intact) using a **two-stage hybrid judging funnel**, and builds a browsable reading archive of **must-read articles strictly scoring ≥ 9.0 / 10**.

### Core Principles
- **Strict Quality Bar:** Only entire articles that strictly meet **all** 9-point criteria are collected. A weaker issue may yield **0** articles; a strong issue may yield **4+** (no per-issue min/max cap).
- **Two-Stage Hybrid Funnel (AiHubMix & OpenRouter Coexisting, Real-Time API Only):** Both stages are designed with care:
  - **Stage 1 (High-Recall Screening):** Fast real-time screening model (`gpt-6-luna` on AiHubMix; `openai/gpt-6-luna` on OpenRouter; `gemini-2.5-flash` when `provider = "google"`) over extracted article text to filter out routine coverage without dropping hidden 9+ gems.
  - **Stage 2 (Strict Multimodal Rubric Judge):** Flagship multimodal judge (`claude-sonnet-5-6` on AiHubMix with top-level `reasoning_effort="low"`, or `anthropic/claude-sonnet-5.6` on OpenRouter with `extra_body={"reasoning": {"effort": "low"}}`, always-on thinking never disabled, no `max_tokens < 1024`, and **158-DPI JPEG** magazine page images + extracted text; `gemini-2.5-pro` with PDF slice + 158-DPI JPEG fallback when `provider = "google"`) so charts, maps, tables, and *Graphic detail* visuals are evaluated alongside prose.
- **Non-Destructive & Incremental:** Source PDFs in the inbox folder are never modified or moved. Already-processed issues are automatically skipped using lightweight JSON state, and interrupted runs resume at the article level.
- **Zero-Recompute Rebuilds:** All judged articles (including < 9.0 ones, sub-scores, strengths, and weaknesses) are archived in clean JSON so `index.html` or PDF exports can be regenerated anytime without calling any LLM API.

---

## 2. Scope & Inputs / Outputs

### 2.1 Inputs
- **Format:** Full weekly print-layout PDFs of *The Economist* (e.g., `The_Economist_Asia_Edition_-_14_November_2026.pdf`), stored in a growing inbox directory (default example: `~/Desktop/Economists_inbox/`).
- **Invocation Modes:** Accepts either a single PDF file path or a directory of PDFs (scanning top-level `*.pdf`).
- **Observed Print-PDF Characteristics (Verified on Real Inbox Issues):**
  - No embedded PDF outline/bookmarks (`doc.get_toc()` is empty).
  - Issue length varies (typically 84–104 pages).
  - Printed **Contents** pages appear dynamically near the front (e.g., pages 3–4 or 5–6), carrying the running header `The Economist <Date>` and heading `Contents`.
  - **Contents titles ≠ Article headlines:** The *Contents* page lists short TOC labels (e.g., `71 The wisdom of pollsters`), whereas the actual article page carries the real headline (e.g., kicker `Election polls`, headline `Surveying the surveys`).
  - Full-page advertisements and multi-page **`SPECIAL ADVERTISEMENT SUPPLEMENT`** advertorials appear between editorial sections (e.g., 8-page sponsored inserts between *China* and *United States*) and lack the editorial running header.
  - Two shorter articles occasionally share a single printed page (e.g., *Leaders* or *Culture* pieces).

### 2.2 Editorial Sections Included vs. Excluded
- **Excluded (never judged as articles):**
  - Cover, back cover, full-page ads, masthead/subscription boilerplate, `SPECIAL ADVERTISEMENT SUPPLEMENT` / sponsored advertorial inserts.
  - Printed `Contents` pages (used solely for indexing/slicing).
  - `The world this week` (Politics & Business short news briefs).
  - `Letters`
  - `Economic & financial indicators`
  - `Crossword` / puzzles
- **Included (judged as candidate articles):**
  - `Leaders`, `By Invitation`, `Briefing`, `Asia`, `China`, `United States`, `The Americas`, `Middle East & Africa`, `Europe`, `Britain`, `International`, `Business`, `Finance & economics`, `Science & technology`, `Culture`, `Graphic detail`, `Obituary`, `1843` / Long Reads, and editorial `Special Report` / `Technology Quarterly` (`增刊`).
  - *Note:* Section allow/deny lists MUST be configurable in `config.toml` to handle new or seasonal *The Economist* sections gracefully (defaulting unknown editorial sections with valid `The Economist <Date>` headers to **included**).

### 2.3 Outputs
Generated into a configurable output directory (default example: `~/Desktop/The-Economist/`):

```text
<output_dir>/
├── index.html                        # Self-contained, searchable, sortable static reading catalog
├── Billion-dollar baby.pdf           # Standalone extracted PDF (full original magazine pages)
├── Surveying the surveys.pdf
├── ...
└── data/
    ├── catalog.json                  # Compiled index across all processed issues
    └── issues/
        ├── 2026-09-05.json           # Full per-issue judgment log (ALL articles, Stage 1 & 2, state)
        ├── 2026-09-12.json
        └── ...
```

---

## 3. Judging Rubric & Selection Logic

### 3.1 Scoring Dimensions (Total: 10.0, `0.5`-point increments)

| Dimension (Chinese) | Field Key | Max Score | Evaluation Criteria |
| --- | --- | ---: | --- |
| **信息增量** | `info_gain` | `3.0` | Does it provide facts, mechanism breakdowns, or first-hand observations rarely seen in daily news? Does it clarify vague claims? |
| **证据与论证** | `evidence_argument` | `3.0` | Is it backed by solid data, interviews, research, or case studies? Does it state boundary conditions, counterexamples, limitations, and uncertainties? |
| **长期价值** | `long_term_value` | `2.0` | After reading, does it leave a reusable analytical framework, comparative perspective, or judgment yardstick (rather than a one-off hot topic)? |
| **阅读回报** | `reading_roi` | `2.0` | After stripping fluff and repetitive setup, does overall substance density and payoff justify its length and reading cost? |

- Every sub-score MUST be a multiple of `0.5` within `[0.0, max]`.
- `total_score` MUST be computed/verified deterministically in Python as:
  ```python
  total_score = info_gain + evidence_argument + long_term_value + reading_roi
  ```

### 3.2 Hard Selection Gates (缺一不可 — ALL Required)
An article is marked `selected = True` **if and only if** all three conditions hold:

1. **Score Threshold:** `total_score >= threshold` (default `9.0`, strictly enforced).
2. **Irreplaceable Standout Strength (`has_irreplaceable_strength == True`):** At least one dimension exhibits an irreplaceable standout strength (e.g., extraordinarily deep on-the-ground reporting, rigorous data/mechanism breakdown, or clarifying a complex controversy with unusual precision), substantiated in `standout_strength` (Chinese).
3. **Full-Read Worthiness (`worth_full_read == True`):** Not merely one strong paragraph padded with filler. The model MUST explicitly articulate **both** the article's strongest point (`standout_strength`, 最突出的长处) and its most obvious flaw (`main_weakness`, 最明显的短板), and **still** conclude the entire article is worth reading end-to-end.

### 3.3 Required Output Fields (Chinese Editorial Copy)
For every Stage 2 judged article:
- `standout_strength` (Chinese, 1–3 sentences): Concrete, evidence-backed strongest merit.
- `main_weakness` (Chinese, 1–3 sentences): Concrete, honest main limitation or weakness (mandatory even for 9.5/10 articles).
- `recommendation_reason` (Chinese, 1–2 concise sentences): Factual, plainspoken summary of *what* the reader gains (matching the style in the reference demo, e.g., *"用 49 个国家的 469 场选举检验民调，把民调误差、投票率估计和胜负预测的误差拆开讲清楚。"*).

---

## 4. System Architecture

```mermaid
flowchart TD
    A["Inbox PDF(s)<br/>(Read-Only)"] --> B["Stage 0: Issue Discovery<br/>& State Check (SHA-256)"]
    B -->|Completed & !force| Z["Skip Issue"]
    B -->|New / Partial / Force| C["Stage 1A: PDF Parsing<br/>& Article Slicing (PyMuPDF)"]
    C --> D["Stage 1B: High-Recall Screening<br/>(OpenRouter openai/gpt-6-luna, Text-Only)"]
    D -->|Below cutoff| F["Save to Issue JSON<br/>(screened_out)"]
    D -->|Candidate| E["Stage 2: Strict Multimodal Judge<br/>(OpenRouter anthropic/claude-sonnet-5.6, 158-DPI JPEG + Text)"]
    E --> G["Deterministic Validation<br/>& Hard-Gate Check"]
    G --> H["Atomic Checkpoint Save<br/>(data/issues/YYYY-MM-DD.json)"]
    H -->|selected == true| I["Export Full-Page Article PDF<br/>(<output_dir>/<Title>.pdf)"]
    H --> J["Compile catalog.json<br/>& Render index.html"]
    I --> J
```

### 4.1 Module Layout (`src/economist_curator/`)

```text
src/economist_curator/
├── __init__.py          # Package metadata & CLI entry point main()
├── cli.py               # argparse/click CLI commands: run, rebuild, inspect, status
├── config.py            # Load config.toml + .env (API_PROVIDER, AIHUBMIX_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY) + defaults
├── models.py            # Pydantic schemas for articles, Stage 1/2 outputs, issue state, catalog
├── pdf/
│   ├── discovery.py     # Issue filename/header date parsing, SHA-256 hashing
│   ├── parser.py        # Contents detection, editorial page classification, article slicing
│   └── exporter.py      # Full-page PDF extraction, filename sanitization & collision handling
├── judging/
│   ├── client.py        # AiHubMix & OpenRouter (openai SDK, real-time only) + Google (google-genai) clients, retries, schema repair, token accounting
│   ├── prompts.py       # Load external prompt templates (defaults + user overrides)
│   ├── stage1.py        # High-recall text screening & multimodal TOC fallback
│   └── stage2.py        # Strict multimodal rubric judging (158-DPI JPEG / PDF slice + target disambiguation)
├── storage/
│   ├── store.py         # Atomic JSON persistence, checkpointing, resume logic
│   └── html_render.py   # Static single-file index.html renderer
└── assets/
    ├── prompts/
    │   ├── stage1.md    # Default Stage 1 screening prompt
    │   └── stage2.md    # Default Stage 2 strict rubric prompt
    └── index.html.tmpl  # Enhanced static HTML template
```

---

## 5. Detailed Pipeline Design

### 5.1 Stage 0 — Issue Discovery & State Check
1. Resolve input path(s): single `.pdf` or all `*.pdf` in the inbox directory, sorted chronologically by issue date.
2. Extract `issue_date` (`YYYY-MM-DD`):
   - Primary: Parse filename (e.g., `The_Economist_Asia_Edition_-_14_November_2026.pdf` → `2026-11-14`, supporting variants like `5_September_2026`, `2026-11-14`, etc.).
   - Fallback: Parse running header from the first editorial page (`The Economist November 14th 2026`).
3. Compute `source_sha256` of the PDF.
4. Check `data/issues/<issue_date>.json`:
   - If `status == "completed"` and `source_sha256` matches and `--force` is not set → **skip** issue immediately.
   - If `status == "in_progress"` or contains `failed` articles → **resume**, processing only articles not yet finalized.
   - Never move, rename, or modify files inside the inbox directory.

### 5.2 Stage 1A — PDF Parsing, Contents Indexing & Article Slicing (`pymupdf`)
> **Implementation note:** Use `import pymupdf` (not deprecated `import fitz`).

1. **Page Classification (All Pages):**
   For each PDF page `idx` (0-based, `pdf_page = idx + 1`), extract header text blocks (top ~12% of page) and body text:
   - Detect `printed_page_num` from header corner digits.
   - Detect `has_editorial_header`: matches `The Economist <Month> <Day>(st|nd|rd|th)? <Year>`.
   - Detect `is_ad_or_advertorial`: lacks editorial header, OR contains `SPECIAL ADVERTISEMENT SUPPLEMENT` / `C002`-only ad placeholder / no editorial section label.
   - Detect `section_header`: top banner label (e.g., `Leaders`, `International`, `Finance & economics`, `Culture`, `Obituary`, `Special report`, etc.).
   - Build a `printed_page -> pdf_page` lookup map (handling any front-matter offset or `Special report` separate numbering cleanly).

2. **Dynamic Contents Parsing:**
   - Locate *Contents* pages within pages `1..12` (pages with editorial header and standalone `Contents` heading, typically 2 consecutive pages).
   - Parse the TOC columns (excluding the `On the cover` promo box and masthead copyright block) into an ordered list of raw entries: `(section, toc_label, printed_start_page, is_supplement)`.
   - **LLM Fallback for Unusual TOC Layouts:** If deterministic column parsing yields fewer than 15 entries or fails sanity checks, render the 2 Contents pages and invoke the Stage 1 Flash-tier model with a strict JSON schema to extract the `(section, toc_label, printed_start_page, is_supplement)` list.
   - Filter out excluded sections (`The world this week`, `Letters`, `Economic & financial indicators`, `Crossword`, etc.).

3. **Article Boundary & End-Page Resolution (Ad-Safe):**
   For each included TOC entry `i` starting on `start_pdf_page`:
   - Upper bound is `next_entry.start_pdf_page` (or last editorial page of the issue).
   - Walk forward page by page from `start_pdf_page`:
     - **Stop immediately before** any page classified as `is_ad_or_advertorial == True` (prevents multi-page advertorials like pp. 35–42 from leaking into the preceding article!).
     - **Stop immediately before** any page whose `section_header` changes to a different section (except continuation into a different layout without header conflict, verified by `⏩` / `▸` continuation glyph).
     - If the next article starts on the **same page** (`next_entry.start_pdf_page == current_page`), `end_pdf_page = start_pdf_page` (shared page).
     - If the next article starts on page `P`, check whether page `P` starts with a continuation symbol (`▸`) or continues the previous article's text before the next article's headline; if so, include `P` in `end_pdf_page`, otherwise `end_pdf_page = P - 1`.

4. **Real Headline & Clean Body Text Extraction:**
   - Because *The Economist*'s TOC uses short labels rather than article headlines, inspect `start_pdf_page` text spans via `page.get_text("dict")` (sorted by reading column order, de-hyphenating line breaks) to extract:
     - `kicker` (rubric above headline, e.g., `Election polls`)
     - `headline` (largest bold/display font span for that article, e.g., `Surveying the surveys`)
     - `standfirst` / deck (if present)
     - `body_text` across `start_pdf_page..end_pdf_page`
   - When multiple articles share `start_pdf_page`, segment blocks by display-headline anchors (or pass the shared-page text with explicit TOC label hint to Stage 1, which confirms `actual_headline`).
   - Assign a stable deterministic `article_id`: e.g., `{issue_date}_p{printed_start:03d}_{index_on_page:02d}` (e.g., `2026-11-14_p071_01`).

### 5.3 Stage 1B — High-Recall Text Screening (AiHubMix `gpt-6-luna` / OpenRouter `openai/gpt-6-luna`)
- **Active Providers & Models (switchable via `API_PROVIDER` in `.env`):**
  - `API_PROVIDER="aihubmix"` (default): `https://aihubmix.com/v1`, `AIHUBMIX_API_KEY`, unprefixed `gpt-6-luna`.
  - `API_PROVIDER="openrouter"`: `https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`, `X-Title` header, prefixed `openai/gpt-6-luna`.
  - `provider = "google"` (kept intact): `GEMINI_API_KEY`, `gemini-2.5-flash`.
- **Mode:** Real-time API call only (no Batch API) with strict structured JSON output (`response_format` `json_schema` on AiHubMix/OpenRouter, with `json_object` fallback + Pydantic repair; `response_mime_type="application/json"` + `response_schema=Stage1Result` on Google).
- **Input:**
  - Issue date, section, TOC label, extracted headline/kicker, printed page range, word count, and extracted clean text.
  - Note: If the article starts on a shared page, explicitly instruct Stage 1 to focus only on the article matching `(section, toc_label, headline)`.
- **Prompt Objective:** High-recall screening aligned with the 4 rubric dimensions. Explicitly warn the model **not** to discard deep investigative reporting, data-driven methodology analyses, *Science & technology* explainers, *Finance & economics* framework pieces, or deeply reported *Culture*/*Obituary* essays.
- **Structured Output (`Stage1LLMOutput` → `Stage1Result`):**
  Fields are ordered deliberately so `signals` and `key_gaps` (why the article might miss 9.0 in Stage 2) precede `preliminary_score` (strict `0.5`-point steps) and `pass_to_stage2`. Text-only Stage 1 headlines are deterministically guarded against replacing the PDF display-font `headline` with a `standfirst`, `kicker`, dateline, or caption.
  ```json
  {
    "confirmed_headline": "Surveying the surveys",
    "article_type": "data_analysis",
    "signals": ["49-country 469-election dataset", "error decomposition framework"],
    "key_gaps": "对发展中国家民调偏差机制讨论相对简略。",
    "preliminary_score": 8.5,
    "pass_to_stage2": true,
    "triage_reason": "基于大规模跨国选举数据集拆解民调误差来源，证据扎实且具有复用价值。"
  }
  ```
- **Pass-Through Rule (Score-Driven + Safety Cap):**
  An article advances to Stage 2 if:
  ```python
  preliminary_score >= config.judging.stage1_cutoff  # default: 8.0
  ```
  After Stage 1 finishes for an issue, an optional per-issue safety guardrail (`config.judging.stage1_max_pass_rate`, default `0.35`; set `0.0` to disable) caps excess candidates by descending `(preliminary_score, word_count)` without ever padding issues whose natural pass rate is below the cap.

### 5.4 Stage 2 — Strict Multimodal Rubric Judge (AiHubMix `claude-sonnet-5-6` / OpenRouter `anthropic/claude-sonnet-5.6`)
- **Active Providers & Models (switchable via `API_PROVIDER` in `.env`):**
  - `API_PROVIDER="aihubmix"` (default): `https://aihubmix.com/v1`, `AIHUBMIX_API_KEY`, unprefixed `claude-sonnet-5-6`, top-level `reasoning_effort="low"`.
  - `API_PROVIDER="openrouter"`: `https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`, `X-Title` header, prefixed `anthropic/claude-sonnet-5.6`, `extra_body={"reasoning": {"effort": "low"}}`.
  - `provider = "google"` (kept intact): `GEMINI_API_KEY`, `gemini-2.5-pro`.
- **Mode:** Real-time API call only (no Batch API) with strict structured JSON output (`Stage2LLMOutput` JSON schema + Pydantic validation & up to 2 schema repair retries), omitting `max_tokens` (never `< 1024`).
- **Thinking / Reasoning Behavior (`claude-sonnet-5-6` / `anthropic/claude-sonnet-5.6`):**
  - Thinking is **always-on**: NEVER pass any parameter disabling thinking (`thinking: {"type": "disabled"}`, `reasoning: {"enabled": false}`, `reasoning: {"effort": "none"}`, or `reasoning: {"max_tokens": 0}`).
  - Pass `reasoning_effort="low"` (AiHubMix) or `extra_body={"reasoning": {"effort": "low"}}` (OpenRouter) when supported, with single-retry fallback omitting reasoning effort if an upstream route returns HTTP 400 rejecting it.
  - Omit `temperature` for Claude Sonnet 5.6 (deprecated/unsupported under Anthropic 5.x adaptive thinking).
- **Hybrid Input Payload:**
  1. **Visual Magazine Page Input:**
     - **AiHubMix & OpenRouter (active channels):** Render every editorial page in `start_pdf_page..end_pdf_page` (excluding skipped ad pages) at **158 DPI JPEG** (`config.judging.stage2_image_dpi = 158`, `jpg_quality = 85`) and attach as OpenAI Chat Completions `image_url` base64 data URLs (`data:image/jpeg;base64,...`).
     - **Google (`provider = "google"`, kept intact):** In-memory lossless PDF slice attached as `types.Part.from_bytes(data=slice_bytes, mime_type="application/pdf")`; if a Long Read slice exceeds `config.judging.max_pdf_mb` (default `15 MB`), render pages at `stage2_image_dpi` (default `158` DPI) JPEG parts instead.
  2. **Target Disambiguation & Extracted Text:** Clearly identify:
     - `target_section`, `target_headline` (from Stage 1 + PDF), `toc_label`, `printed_pages`
     - Extracted text (as a reading aid alongside the PDF pages)
     - Explicit instruction: *"If multiple articles appear on the first or last PDF page, evaluate ONLY the target article identified above and ignore neighboring articles."*
- **Calibration Prompting:**
  - Embed the user's exact Chinese rubric verbatim (3 + 3 + 2 + 2 = 10, 9-point hard gates, full-read check).
  - Include anti-inflation calibration guidance: a typical good *The Economist* article scores **7.0–8.0**; **8.5** is very strong but falls just short on one dimension or has noticeable padding/thinness; **9.0** is rare (typically 0–4 articles per weekly issue); **9.5** is exceptional and memorable months later; **10.0** is virtually reserved for landmark journalism.
  - Require the model to fill `standout_strength` and `main_weakness` **before** committing to `worth_full_read` (order fields deliberately in the schema!).
- **Structured Output (`Stage2Result`):**
  ```json
  {
    "confirmed_headline": "Surveying the surveys",
    "confirmed_printed_pages": "71-73",
    "scores": {
      "info_gain": 3.0,
      "evidence_argument": 3.0,
      "long_term_value": 2.0,
      "reading_roi": 1.5
    },
    "has_irreplaceable_strength": true,
    "standout_strength": "基于49国469场选举的实证检验，清晰拆分了样本偏差、投票率估计误差与胜负预测误差。",
    "main_weakness": "对发展中国家与非民主制度下民调失效的机制讨论相对简略。",
    "worth_full_read": true,
    "recommendation_reason": "用 49 个国家的 469 场选举检验民调，把民调误差、投票率估计和胜负预测的误差拆开讲清楚。"
  }
  ```
- **Deterministic Post-Validation (Python):**
  - Verify all 4 sub-scores are multiples of `0.5` and within range.
  - Compute `total_score = round(sum(scores), 1)`.
  - Compute final decision:
    ```python
    selected = (
        total_score >= config.judging.threshold  # default 9.0
        and result.has_irreplaceable_strength
        and result.worth_full_read
    )
    ```

### 5.5 Stage 3 — PDF Export, JSON Persistence & HTML Catalog

#### Standalone PDF Export
- For every `selected == True` article:
  - Extract the **full original magazine pages** covering `start_pdf_page..end_pdf_page` using `pymupdf` (lossless, preserves original typography, charts, and layout).
  - Filename sanitization:
    - Base name = `confirmed_headline` (preserving readable spacing and punctuation like commas/hyphens as in the demo: `After drought, the deluge.pdf`, `Turning-point.pdf`).
    - Strip filesystem-unsafe characters (`/ \ : * ? " < > |` and control chars; collapse whitespace; trim trailing dots/spaces).
    - **Collision Handling:** If `<output_dir>/<name>.pdf` already exists and belongs to a **different** `article_id`, disambiguate as `<name> (<YYYY-MM-DD>).pdf` (and `<name> (<YYYY-MM-DD> p<page>).pdf` if still colliding). Record exact `exported_pdf` filename in the issue JSON.
  - On `rebuild` (or `--force`), optionally remove stale exported PDFs that were previously exported for that issue if an article is no longer selected (only deleting files tracked in `data/issues/*.json`, never unrelated user files).

#### Enhanced Static `index.html`
- **Self-contained single file:** Pure HTML + CSS + vanilla JS; zero external network/CDN dependencies; opens cleanly via `file://`.
- **Preserves all demo capabilities:**
  - Year navigation tabs (`全部`, `2026`, …) + previous/next year buttons + date-span summary (`2026 年 · 共 N 篇 · YYYY-MM-DD 至 YYYY-MM-DD`).
  - Live search across title, section, issue date, score, recommendation reason, strengths, and weaknesses.
  - Sortable columns: `分数` (default descending), `文章`, `期号与原刊页码`.
  - Visual emphasis (`<strong>`) for scores `>= 9.5`.
  - Clean `增刊` formatting when `is_supplement == true`.
  - Properly URL-encoded relative links (`urllib.parse.quote`) to each exported PDF.
- **Enhancements over the demo:**
  - **Expandable Rubric Breakdown per Row:** Each row includes a subtle toggle (`详情` / `<details>` panel) revealing:
    - Section tag (e.g., `International`, `Finance & economics`)
    - 4-dimension sub-score badges: `信息增量 3/3` · `证据与论证 3/3` · `长期价值 2/2` · `阅读回报 1.5/2`
    - **最突出长处:** `standout_strength`
    - **最明显短板:** `main_weakness`
  - **Section Filter:** Compact dropdown/chips to filter by *The Economist* section alongside the search box.
  - **Local Read/Unread Tracking (Lightweight):** Optional unobtrusive checkbox per row stored in browser `localStorage` keyed by `article_id` (with a quick filter for "未读" / "全部").

---

## 6. Data Schema (JSON Storage)

### 6.1 Per-Issue File (`<output_dir>/data/issues/YYYY-MM-DD.json`)

```json
{
  "schema_version": 1,
  "issue_date": "2026-11-14",
  "source_filename": "The_Economist_Asia_Edition_-_14_November_2026.pdf",
  "source_sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "page_count": 104,
  "status": "completed",
  "processed_at": "2026-12-24T16:30:00+08:00",
  "config_snapshot": {
    "provider": "openrouter",
    "stage1_model": "openai/gpt-6-luna",
    "stage2_model": "anthropic/claude-sonnet-5.6",
    "stage1_cutoff": 7.5,
    "threshold": 9.0
  },
  "usage": {
    "stage1_input_tokens": 92400,
    "stage1_output_tokens": 8100,
    "stage2_input_tokens": 64200,
    "stage2_output_tokens": 6500
  },
  "articles": [
    {
      "article_id": "2026-11-14_p071_01",
      "section": "International",
      "toc_label": "The wisdom of pollsters",
      "kicker": "Election polls",
      "headline": "Surveying the surveys",
      "is_supplement": false,
      "printed_page_start": 71,
      "printed_page_end": 73,
      "pdf_page_start": 71,
      "pdf_page_end": 73,
      "word_count": 2150,
      "status": "judged",
      "error": null,
      "stage1": {
        "confirmed_headline": "Surveying the surveys",
        "article_type": "data_analysis",
        "preliminary_score": 8.5,
        "pass_to_stage2": true,
        "signals": ["49-country dataset", "error decomposition"],
        "triage_reason": "基于跨国选举数据集系统拆解民调误差来源。"
      },
      "stage2": {
        "confirmed_headline": "Surveying the surveys",
        "scores": {
          "info_gain": 3.0,
          "evidence_argument": 3.0,
          "long_term_value": 2.0,
          "reading_roi": 1.5
        },
        "total_score": 9.5,
        "has_irreplaceable_strength": true,
        "standout_strength": "用49国469场选举的实证数据把民调误差、投票率估计和胜负预测误差拆分清楚。",
        "main_weakness": "对发展中国家民调样本偏差的结构性原因着墨不多。",
        "worth_full_read": true,
        "recommendation_reason": "用 49 个国家的 469 场选举检验民调，把民调误差、投票率估计和胜负预测的误差拆开讲清楚。"
      },
      "selected": true,
      "exported_pdf": "Surveying the surveys.pdf"
    }
  ]
}
```

### 6.2 Compiled Catalog (`<output_dir>/data/catalog.json`)
Aggregates summary metadata across all issues + the flat list of all `selected == true` articles (used to render `index.html` cleanly and quickly). Fully derivable from `data/issues/*.json`.

### 6.3 Article Status State Machine
Each article tracks an explicit `status` for resumability:
- `extracted` → parsed from PDF, awaiting Stage 1
- `screened_out` → Stage 1 completed, did not advance to Stage 2
- `screened_in` → Stage 1 completed, awaiting Stage 2
- `judged` → Stage 2 completed (final; `selected` is `true` or `false`)
- `failed` → failed after retries (`error` populated; automatically retried on next `run`)

Issue `status` is `"completed"` only when **every** article is in `{screened_out, judged}`; otherwise `"in_progress"` or `"partial_error"`.

---

## 7. CLI & Configuration Specification

### 7.1 Configuration (`config.toml` + Environment Variables)
Search order: `--config <path>` → `./config.toml` → `~/.config/economist-curator/config.toml` → built-in defaults.

```toml
[paths]
inbox_dir = "~/Desktop/Economists_inbox"
output_dir = "~/Desktop/The-Economist"

[models]
# Default provider when API_PROVIDER is not set in env / .env:
# "aihubmix" (default), "openrouter", or "google" (real-time API only, no Batch API).
provider = "aihubmix"
stage2_reasoning_effort = "low"

[models.aihubmix]
base_url = "https://aihubmix.com/v1"
stage1 = "gpt-6-luna"
stage2 = "claude-sonnet-5-6"

[models.openrouter]
base_url = "https://openrouter.ai/api/v1"
stage1 = "openai/gpt-6-luna"
stage2 = "anthropic/claude-sonnet-5.6"

[judging]
stage1_cutoff = 8.0
stage1_max_pass_rate = 0.35
threshold = 9.0
concurrency = 3
temperature = 0.2
max_pdf_mb = 15.0
stage2_image_dpi = 158
# Optional custom prompt files (defaults to bundled prompts)
stage1_prompt_file = ""
stage2_prompt_file = ""

[sections]
exclude = [
  "The world this week",
  "Letters",
  "Economic & financial indicators",
  "Crossword",
]
```

- **Provider Switch & API Keys (`.env` / Environment Variables):**
  - `API_PROVIDER`: Switch between `"aihubmix"` (default) and `"openrouter"` (or `"google"`) anytime via `.env` or environment variables (overridable via `--provider`).
  - `AIHUBMIX_API_KEY`: Required when `API_PROVIDER="aihubmix"`.
  - `OPENROUTER_API_KEY`: Required when `API_PROVIDER="openrouter"`.
  - `GEMINI_API_KEY`: Required when `provider = "google"`.
  - Never store API keys in `config.toml`, commit `.env`, or log keys.

### 7.2 CLI Commands (`economist-curator`)

| Command | Purpose | Key Flags |
| --- | --- | --- |
| `economist-curator run [TARGET]` | Scan `TARGET` (single PDF or inbox folder; defaults to `paths.inbox_dir`), skip completed issues, run Stage 1 → Stage 2 → export PDFs → update JSON & `index.html`. | `--output`, `--config`, `--provider`, `--force`, `--dry-run`, `--stage1-only`, `--concurrency`, `--stage1-model`, `--stage2-model`, `--stage1-cutoff`, `--stage1-max-pass-rate` |
| `economist-curator rebuild` | Re-evaluate selection from saved JSON (`data/issues/*.json`), optionally offline Stage 1 retriage & headline repair (`--retriage`), re-export PDFs if needed, regenerate `catalog.json` & `index.html`, and optionally write a public link-free `index.html` (`--public-out`) with **0 LLM API calls**. | `--output`, `--inbox`, `--threshold`, `--prune-unselected`, `--retriage`, `--stage1-cutoff`, `--stage1-max-pass-rate`, `--fix-headlines`, `--public-out` |
| `economist-curator inspect <TARGET>` | For a PDF: print detected Contents, editorial/ad page map, and sliced articles (no API calls). For an issue date (e.g. `2026-11-14`): print score table including near-misses (`8.0–8.5`) and failures. | `--min-score`, `--all` |
| `economist-curator status` | Print table of all inbox PDFs vs. state (`completed`, `in_progress`, `unprocessed`), selected counts, and cumulative token usage. | `--inbox`, `--output` |

### 7.3 Terminal UX During `run`
- Print clear stage-by-stage progress per issue:
  - `[1/9] 2026-09-05 (84 pp.) → 56 articles extracted`
  - `Stage 1 (openai/gpt-6-luna): 56/56 done → 14 candidates (25%)`
  - `Stage 2 (anthropic/claude-sonnet-5.6): 14/14 done → 2 selected (≥ 9.0)`
  - `Exported 2 PDFs, updated index.html`
- At completion, print summary: issues processed/skipped, articles screened/judged/selected, failures (if any), and total input/output tokens per model.

---

## 8. Error Handling & Resilience Strategy

| Failure Mode | Handling Strategy |
| --- | --- |
| **API Rate Limit (HTTP 429) / Transient Server Error (500/503) / Timeout** | Exponential backoff with jitter (e.g., `2s, 4s, 8s, 16s, 32s`, max 5 attempts). Respect `Retry-After` header if present. Concurrency bounded via semaphore (default `3`). |
| **Malformed JSON / Schema Violation / Invalid Half-Point Score** | Validate immediately with Pydantic. On validation error, retry up to 2 times appending a concise validation error message to the prompt; if still failing, mark article `status = "failed"` with raw error logged. |
| **Mid-Run Crash / Ctrl+C / Network Drop** | Checkpoint issue JSON atomically (`<file>.tmp` + `os.replace`) after **each** completed article (or small batch). Next `economist-curator run` resumes seamlessly from unfinished/failed articles without re-billing completed ones. |
| **Missing or Non-Standard Contents Page** | Primary heuristic parser checks pages `1..12`. If parsing fails or finds `< 15` entries, automatically fall back to a Stage-1 Flash multimodal TOC extraction on the Contents pages; if still unresolved, log clear diagnostic error and skip issue without crashing the batch. |
| **Advertorials / Ads Inside Page Gaps** | Page classifier marks pages without `The Economist <Date>` header or containing `SPECIAL ADVERTISEMENT SUPPLEMENT` as non-editorial so article end-pages never absorb ad inserts. |
| **Shared Pages (Multiple Articles on One Page)** | Export keeps full original magazine page(s). Stage 1 & Stage 2 prompts explicitly specify `(section, toc_label, headline, kicker)` so Gemini judges only the target article. |
| **Oversized Stage 2 PDF Slice (> 15 MB, Google provider) / OpenRouter Visual Input** | OpenRouter always renders pages at 158-DPI JPEG (`image_url` data URLs); Google sends lossless PDF slices and automatically falls back to 158-DPI JPEG parts when `> max_pdf_mb`. |
| **Corrupted / Unreadable PDF** | Catch `pymupdf.FileDataError`, log filename + error, mark issue failed in summary, and continue processing remaining inbox PDFs. |
| **File System Safety** | Atomic writes (`tmp` + `os.replace`) for all JSON files and `index.html`. Sanitize all exported PDF filenames and disambiguate title collisions deterministically. |

---

## 9. Testing & Validation Plan

### 9.1 Unit Tests (`pytest`, Offline / Zero API Calls)
1. **Issue Discovery (`test_discovery.py`):**
   - Parse all filename formats (`5_September_2026`, `14_November_2026`, ISO dates) and fallback header dates.
   - Verify SHA-256 change detection and read-only inbox guarantee.
2. **PDF Parsing & Slicing (`test_parser.py`):**
   - Synthetic PyMuPDF fixture PDFs covering:
     - Contents on pages 3–4 vs. 5–6.
     - Excluded sections (*The world this week*, *Letters*, *Indicators*, *Crossword*) filtered out.
     - Multi-page `SPECIAL ADVERTISEMENT SUPPLEMENT` inserted between two sections (verify previous article stops *before* the advertorial).
     - Shared page with 2 articles (verify both articles get clean `article_id`s and accurate page ranges).
     - Contents label vs. actual article headline resolution.
     - Special Report (`增刊`) flag & page range formatting.
3. **Rubric & Gate Validation (`test_models.py`):**
   - Enforce `0.5`-increment bounds (`info_gain <= 3.0`, `evidence_argument <= 3.0`, `long_term_value <= 2.0`, `reading_roi <= 2.0`).
   - Verify `total_score` recomputation catches mismatched totals.
   - Verify all 3 hard gates:
     - `total == 9.0`, `has_irreplaceable_strength == True`, `worth_full_read == True` → `selected = True`
     - `total == 9.5`, `worth_full_read == False` → `selected = False`
     - `total == 9.0`, `has_irreplaceable_strength == False` → `selected = False`
     - `total == 8.5`, both booleans `True` → `selected = False`
   - Verify an issue with **0** qualifying articles completes cleanly with 0 exported PDFs.
4. **Exporter & HTML Renderer (`test_export_html.py`):**
   - Filename sanitization (`Shock, shocked?` → `Shock, shocked.pdf`, slashes/colons removed).
   - Cross-issue duplicate title collision produces `Title (2026-11-14).pdf`.
   - HTML escaping (no XSS from special characters in headlines/reasons), URL-encoded `href`, valid `data-date`/`data-year`, expandable sub-scores/strength/weakness blocks rendered properly.
5. **State & Checkpointing (`test_store.py`):**
   - Atomic write behavior, skip completed issues, resume `in_progress` issues without re-running `judged`/`screened_out` articles, retry `failed` articles, `--force` re-run behavior.

### 9.2 Integration Tests (Mocked `google-genai` Client)
- End-to-end test running `economist-curator run` on a 2-issue synthetic inbox directory with a stubbed Gemini client:
  - Assert Stage 1 receives **text-only** payloads.
  - Assert Stage 2 receives **PDF bytes (`application/pdf`) + target disambiguation text** only for candidates passing Stage 1.
  - Assert simulated exception on article #3 marks it `failed`, saves checkpoint, and a second `run` calls Gemini **only** for article #3 (0 duplicate calls for already-judged articles).
  - Assert `economist-curator rebuild --threshold 8.5` updates `index.html` and exports additional PDFs with **0** Gemini API calls.

### 9.3 Live Verification & Calibration Protocol (Developer / User Sign-Off)
1. **Dry-Run Slicing Audit (0 API Cost):**
   Run `economist-curator run --dry-run` across all 9 real PDFs in `~/Desktop/Economists_inbox/` and verify:
   - Every issue's Contents pages are detected.
   - Zero ads or `SPECIAL ADVERTISEMENT SUPPLEMENT` pages leak into article slices.
   - Known benchmark articles (e.g., `Surveying the surveys` pp. 71–73 of `2026-11-14`, `Billion-dollar baby` pp. 76–78 of `2026-09-05`) have exact page ranges and real headlines.
2. **Single-Issue Live Calibration:**
   Run on 1–2 real issues (e.g., `2026-11-14` and `2026-09-05`) and compare:
   - Stage 1 pass-through rate (target: ~20–35% of articles, achieving high recall on known strong articles).
   - Stage 2 score distribution (target: realistic bell curve centered around 7.0–8.0, with 0–4 articles ≥ 9.0 per issue; no score inflation).
   - Inspect `index.html` directly in a browser via `file://` to verify PDF links, sorting, search, year tabs, section filters, and expandable rubric details.

---

## 10. Recommended Implementation Milestones

1. **Milestone 1 — Core Models, Config & PDF Slicer (`inspect` + `--dry-run`):**
   Implement `config.py`, `models.py`, `pdf/discovery.py`, `pdf/parser.py`, and verify clean slicing across all real inbox PDFs.
2. **Milestone 2 — Two-Stage Hybrid Gemini Engine & Checkpointing (`run`):**
   Implement `judging/client.py`, `prompts.py`, `stage1.py`, `stage2.py`, `storage/store.py`, with retries, concurrency, token tracking, and article-level resume.
3. **Milestone 3 — PDF Export, Enhanced `index.html` & `rebuild` / `status`:**
   Implement `pdf/exporter.py`, `storage/html_render.py`, and full CLI polish.
4. **Milestone 4 — Test Suite & Live Calibration:**
   Complete offline `pytest` unit + mocked integration tests, then calibrate Stage 1/2 prompts on 1–2 real issues before processing the full 3-month backlog.

---

## Implementation Phases

- [x] **Phase 1 — Foundation: Domain Models, Config & CLI Skeleton:** Implement Pydantic rubric/state models (`0.5`-step validation, deterministic `total_score`, and the 3 hard selection gates), `config.toml` + `.env`/`GEMINI_API_KEY` loading, and the `economist-curator` CLI shell (`run`, `rebuild`, `inspect`, `status`).
- [x] **Phase 2 — PDF Discovery, Contents Parsing & Article Slicing `[HIGH RISK — Needs Real-Data Verification]`:** Implement read-only inbox discovery, editorial vs. ad/`SPECIAL ADVERTISEMENT SUPPLEMENT` page classification, dynamic printed *Contents* parsing, ad-safe boundary stopping, real headline extraction, and `inspect <pdf>` / `run --dry-run`. **Real-data gate:** Verify `--dry-run` across all real weekly PDFs in `~/Desktop/Economists_inbox/` to confirm zero advertorial leakage, accurate shared-page handling, and exact headlines/page ranges.
- [x] **Phase 3 — Atomic JSON State, Full-Page PDF Export & Enhanced `index.html`:** Implement atomic per-issue JSON persistence (`data/issues/YYYY-MM-DD.json`), `data/catalog.json`, lossless full-page PDF export with filename sanitization/collision handling, the self-contained static `index.html` catalog, and zero-API `rebuild` / `status` / `inspect <YYYY-MM-DD>`.
- [x] **Phase 4 — Two-Stage Hybrid Judging Engine `[HIGH RISK — Needs Real-Data Verification]`:** Implement dual-provider real-time judging clients — active **OpenRouter** (`openai` SDK, `https://openrouter.ai/api/v1`, `openai/gpt-6-luna` Stage 1, `anthropic/claude-sonnet-5.6` Stage 2 with always-on thinking + `reasoning.effort="low"` and 158-DPI JPEG visual input, real-time API only) and intact **Google Gemini** (`google-genai`, PDF slice + 158-DPI JPEG fallback) — with 429/5xx exponential backoff/jitter, Pydantic schema repair, token accounting, externalizable prompts, TOC LLM fallback, and sequential end-to-end `run`. **Real-data gate:** Calibrate live on 1–2 real issues to verify Stage 1 recall, Stage 2 score distribution (no score inflation, strict ≥ 9.0 bar), and shared-page target disambiguation.
- [x] **Phase 5 — Concurrency, Crash-Resume Hardening & End-to-End Integration:** Add bounded concurrency with thread-safe PyMuPDF extraction and atomic checkpointing, live progress/token reporting, `KeyboardInterrupt` and corrupt-PDF recovery, full mocked E2E integration tests, and final browser (`file://`) verification of `index.html` and exported PDFs.
