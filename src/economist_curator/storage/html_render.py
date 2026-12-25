"""Self-contained static HTML reading catalog renderer."""

from __future__ import annotations

import html
from importlib import resources
from pathlib import Path
from urllib.parse import quote

from economist_curator.models import Catalog, CatalogEntry
from economist_curator.storage.store import atomic_write_text

_DEFAULT_TITLE = "The Economist 精选归档"
_LOCAL_FOOTER_HTML = "Economist Curator · 纯本地静态归档（离线可打开）"
_PUBLIC_REPO_URL = "https://github.com/longxylab/economist-curator"
_PUBLIC_FOOTER_HTML = (
    f'Powered by <a href="{_PUBLIC_REPO_URL}" '
    'target="_blank" rel="noopener noreferrer">economist-curator</a>'
)


def _load_template() -> str:
    return (
        resources.files("economist_curator.assets")
        .joinpath("index.html.tmpl")
        .read_text(encoding="utf-8")
    )


def _format_subscore(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def _format_pages(start: int, end: int) -> str:
    if start == end:
        return f"p.{start}"
    return f"p.{start}-{end}"


def _build_summary_text(entries: list[CatalogEntry]) -> str:
    count = len(entries)
    if count == 0:
        return "全部 · 共 0 篇"
    dates = sorted(entry.issue_date for entry in entries)
    if dates[0] == dates[-1]:
        return f"全部 · 共 {count} 篇 · {dates[0]}"
    return f"全部 · 共 {count} 篇 · {dates[0]} 至 {dates[-1]}"


def _render_year_tabs(entries: list[CatalogEntry]) -> str:
    years = sorted({entry.year for entry in entries})
    tabs = [
        '<button type="button" class="year-btn active" role="tab" '
        'aria-selected="true" data-year-tab="all">全部</button>'
    ]
    for year in years:
        tabs.append(
            f'<button type="button" class="year-btn" role="tab" '
            f'aria-selected="false" data-year-tab="{year}">{year}</button>'
        )
    return "\n          ".join(tabs)


def _render_section_options(entries: list[CatalogEntry]) -> str:
    sections = sorted({entry.section for entry in entries})
    options = [
        f'<option value="{html.escape(section, quote=True)}">'
        f"{html.escape(section)}</option>"
        for section in sections
    ]
    return "\n          ".join(options)


def _render_article_row(entry: CatalogEntry, *, include_pdf_links: bool = True) -> str:
    article_id_attr = html.escape(entry.article_id, quote=True)
    section_attr = html.escape(entry.section, quote=True)
    section_text = html.escape(entry.section)
    headline_text = html.escape(entry.headline)
    headline_lower_attr = html.escape(entry.headline.casefold(), quote=True)
    date_attr = html.escape(entry.issue_date, quote=True)
    score_str = f"{entry.total_score:.1f}"

    is_high = entry.total_score >= 9.5
    score_cell_class = "col-score is-high" if is_high else "col-score"
    score_html = f"<strong>{score_str}</strong>" if is_high else f'<span class="score-val">{score_str}</span>'

    if include_pdf_links:
        if entry.exported_pdf:
            encoded_href = quote(entry.exported_pdf, safe="")
            title_html = (
                f'<a class="article-link" href="{html.escape(encoded_href, quote=True)}" '
                f'target="_blank" rel="noopener">{headline_text}</a>'
            )
        else:
            title_html = (
                f'<span class="article-title-plain">{headline_text}</span>'
                f'<span class="pdf-missing-note">(PDF 未导出)</span>'
            )
    else:
        title_html = f'<span class="article-title-plain">{headline_text}</span>'

    kicker_html = (
        f'<span class="article-kicker">{html.escape(entry.kicker)}</span>'
        if entry.kicker
        else ""
    )

    reason_text = html.escape(entry.recommendation_reason)
    strength_text = html.escape(entry.standout_strength)
    weakness_text = html.escape(entry.main_weakness)

    s = entry.scores
    badges_html = (
        f'<span class="score-badge">信息增量 {_format_subscore(s.info_gain)}/3</span>'
        f'<span class="score-badge">证据与论证 {_format_subscore(s.evidence_argument)}/3</span>'
        f'<span class="score-badge">长期价值 {_format_subscore(s.long_term_value)}/2</span>'
        f'<span class="score-badge">阅读回报 {_format_subscore(s.reading_roi)}/2</span>'
    )

    pages_str = _format_pages(entry.printed_page_start, entry.printed_page_end)
    supplement_badge = '<span class="badge-supplement">增刊</span>' if entry.is_supplement else ""

    search_parts = [
        entry.headline,
        entry.kicker or "",
        entry.section,
        entry.issue_date,
        score_str,
        pages_str,
        entry.recommendation_reason,
        entry.standout_strength,
        entry.main_weakness,
        "增刊" if entry.is_supplement else "",
    ]
    search_blob = html.escape(" ".join(p for p in search_parts if p).casefold(), quote=True)

    return (
        f'          <tr class="article-row" '
        f'data-article-id="{article_id_attr}" '
        f'data-year="{entry.year}" '
        f'data-date="{date_attr}" '
        f'data-score="{score_str}" '
        f'data-section="{section_attr}" '
        f'data-title="{headline_lower_attr}" '
        f'data-page="{entry.printed_page_start}" '
        f'data-search="{search_blob}">\n'
        f'            <td class="col-read">'
        f'<input type="checkbox" class="read-toggle" aria-label="标记《{html.escape(entry.headline, quote=True)}》已读">'
        f"</td>\n"
        f'            <td class="{score_cell_class}">{score_html}</td>\n'
        f'            <td class="col-article">\n'
        f'              <div class="article-header-line">{title_html}{kicker_html}</div>\n'
        f'              <p class="article-reason">{reason_text}</p>\n'
        f'              <details class="rubric-details">\n'
        f"                <summary>详情</summary>\n"
        f'                <div class="rubric-panel">\n'
        f'                  <div class="rubric-meta-row">'
        f'<span class="section-tag">{section_text}</span>{badges_html}</div>\n'
        f'                  <p class="rubric-critique"><strong>最突出长处：</strong>{strength_text}</p>\n'
        f'                  <p class="rubric-critique"><strong>最明显短板：</strong>{weakness_text}</p>\n'
        f"                </div>\n"
        f"              </details>\n"
        f"            </td>\n"
        f'            <td class="col-issue">{date_attr}'
        f'<span class="issue-pages">{supplement_badge}{html.escape(pages_str)}</span></td>\n'
        f"          </tr>"
    )


def render_index_html(
    catalog: Catalog,
    *,
    title: str = _DEFAULT_TITLE,
    include_pdf_links: bool = True,
) -> str:
    """Render a self-contained static HTML catalog from a compiled ``Catalog``."""
    entries = list(catalog.selected_articles)
    template = _load_template()

    generated_display = catalog.generated_at.strftime("%Y-%m-%d %H:%M")
    rows_html = "\n".join(
        _render_article_row(entry, include_pdf_links=include_pdf_links)
        for entry in entries
    )
    empty_state_class = " hidden" if entries else ""
    footer_html = _LOCAL_FOOTER_HTML if include_pdf_links else _PUBLIC_FOOTER_HTML

    replacements = {
        "{{TITLE}}": html.escape(title),
        "{{ISSUE_COUNT}}": str(len(catalog.issues)),
        "{{GENERATED_AT}}": html.escape(generated_display),
        "{{YEAR_TABS}}": _render_year_tabs(entries),
        "{{SUMMARY_TEXT}}": html.escape(_build_summary_text(entries)),
        "{{SECTION_OPTIONS}}": _render_section_options(entries),
        "{{TABLE_ROWS}}": rows_html,
        "{{EMPTY_STATE_CLASS}}": empty_state_class,
        "{{FOOTER_HTML}}": footer_html,
    }

    rendered = template
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def write_index_html(
    catalog: Catalog,
    output_path: Path | str,
    *,
    title: str = _DEFAULT_TITLE,
    include_pdf_links: bool = True,
) -> Path:
    """Render and atomically write ``index.html`` to ``output_path``."""
    content = render_index_html(
        catalog,
        title=title,
        include_pdf_links=include_pdf_links,
    )
    return atomic_write_text(output_path, content)
