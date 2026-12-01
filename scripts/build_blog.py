#!/usr/bin/env python3
"""Compilador reproducible del Reporte Técnico Markdown a Blog HTML estático.

Lee ``reports/reporte_tecnico.md``, copia automáticamente todas las figuras
referenciadas hacia ``docs/figures/`` preservando su jerarquía por módulo
(``m1/``, ``m2/``, ``m3/``) y genera ``docs/index.html`` listo para abrir en
local o desplegar directamente en GitHub Pages.

Características clave:
    - Cero dependencias externas fuera de la librería estándar de Python.
    - Protección estricta de bloques matemáticos LaTeX (``$$...$$`` e inline
      ``$...$``) antes del parseo Markdown, evitando que guiones bajos ``_`` o
      barras invertidas ``\\`` se corrompan antes de que MathJax 3 los renderice.
    - Soporte completo de tablas GFM con alineación y contenedor responsivo,
      bloques de código, listas anidadas, alertas estilo GitHub (``[!NOTE]``,
      ``[!IMPORTANT]``, ``[!WARNING]``), figuras centradas con pie de foto y
      tabla de contenidos (TOC) lateral fija en escritorio y colapsable en móvil.

Uso desde la raíz del repositorio:
    python scripts/build_blog.py
"""

from __future__ import annotations

import argparse
import html
import re
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "reports" / "reporte_tecnico.md"
DEFAULT_OUTPUT = PROJECT_ROOT / "docs" / "index.html"


@dataclass
class TocEntry:
    """Entrada jerárquica para la Tabla de Contenidos (TOC)."""

    level: int
    title_html: str
    title_plain: str
    slug: str


def slugify(text: str, used: Dict[str, int]) -> str:
    """Genera un identificador HTML determinista y único libre de acentos."""
    clean = re.sub(r"`([^`]*)`", r"\1", text)
    clean = re.sub(r"\$([^$]*)\$", r"\1", clean)
    clean = re.sub(r"[*_~]", "", clean)
    norm = unicodedata.normalize("NFKD", clean)
    ascii_text = "".join(ch for ch in norm if not unicodedata.combining(ch))
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    if not slug:
        slug = "seccion"
    count = used.get(slug, 0)
    used[slug] = count + 1
    return slug if count == 0 else f"{slug}-{count + 1}"


class ProtectedStore:
    """Almacena fragmentos protegidos (código y LaTeX) mediante tokens opacos."""

    def __init__(self) -> None:
        self._items: Dict[str, str] = {}
        self._counter: int = 0

    def put(self, rendered_html: str) -> str:
        token = f"@@PROTECTEDTOKEN{self._counter:06d}@@"
        self._counter += 1
        self._items[token] = rendered_html
        return token

    def restore(self, text: str) -> str:
        # Restauración iterativa por si un bloque externo envuelve tokens internos
        prev = None
        curr = text
        while prev != curr and "@@PROTECTEDTOKEN" in curr:
            prev = curr
            for tok, val in self._items.items():
                if tok in curr:
                    curr = curr.replace(tok, val)
        return curr


def copy_and_rewrite_image(
    raw_src: str,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
) -> str:
    """Copia una imagen local hacia ``docs/figures/...`` y devuelve su ruta relativa."""
    if re.match(r"^(https?:|data:|mailto:)", raw_src.strip(), flags=re.IGNORECASE):
        return raw_src.strip()

    rel_clean = raw_src.strip().replace("\\", "/")
    src_path = (source_md_dir / rel_clean).resolve()
    if not src_path.exists():
        # Intento secundario relativo a la raíz del proyecto
        alt_path = (PROJECT_ROOT / rel_clean).resolve()
        if alt_path.exists():
            src_path = alt_path
        else:
            raise FileNotFoundError(
                f"Imagen referenciada en Markdown no existe en disco: '{raw_src}' "
                f"(buscada en {src_path})"
            )

    # Normalizar ruta destino bajo docs/figures/...
    if rel_clean.startswith("reports/figures/"):
        target_rel = Path("figures") / rel_clean[len("reports/figures/") :]
    elif rel_clean.startswith("figures/"):
        target_rel = Path(rel_clean)
    else:
        target_rel = Path("figures") / src_path.name

    dst_path = (docs_dir / target_rel).resolve()
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_path, dst_path)
    copied_log.append((src_path, dst_path))
    return target_rel.as_posix()


def format_inline(
    text: str,
    store: ProtectedStore,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
) -> str:
    """Procesa formato inline protegiendo primero código inline y fórmulas ``$...$``."""
    # 1. Proteger spans de código inline `...` (evita tocar _ o $ dentro de backticks)
    def _repl_code(match: re.Match[str]) -> str:
        code_raw = match.group(1)
        if re.match(
            r"^\[(pendiente|prompt literal pendiente|respuesta literal pendiente|transcripci[oó]n pendiente|espacio reservado)",
            code_raw,
            flags=re.IGNORECASE,
        ):
            return store.put(f'<span class="pending-pill">{html.escape(code_raw)}</span>')
        return store.put(f"<code>{html.escape(code_raw)}</code>")

    text = re.sub(r"`([^`\n]+)`", _repl_code, text)

    # 2. Proteger matemáticas en bloque residuales $$...$$ si aparecieran inline
    def _repl_disp_math(match: re.Match[str]) -> str:
        latex = html.escape(match.group(1), quote=False)
        return store.put(f'<div class="math-block">$${latex}$$</div>')

    text = re.sub(r"\$\$(.+?)\$\$", _repl_disp_math, text, flags=re.DOTALL)

    # 3. Proteger matemáticas inline $...$ preservando intactos _ y \
    def _repl_inline_math(match: re.Match[str]) -> str:
        latex = html.escape(match.group(1), quote=False)
        return store.put(f'<span class="math-inline">${latex}$</span>')

    text = re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$", _repl_inline_math, text)

    # 4. Preservar saltos <br> explícitos usados dentro de celdas de tablas GFM
    text = re.sub(
        r"<br\s*/?>",
        lambda _: store.put("<br>"),
        text,
        flags=re.IGNORECASE,
    )

    # 5. Imágenes inline ![alt](src)
    def _repl_img(match: re.Match[str]) -> str:
        alt_txt = html.escape(match.group(1).strip())
        rewritten = copy_and_rewrite_image(match.group(2), source_md_dir, docs_dir, copied_log)
        src_esc = html.escape(rewritten)
        return store.put(
            f'<a href="{src_esc}" target="_blank" rel="noopener" class="fig-link" '
            f'title="Abrir imagen en tamaño completo">'
            f'<img src="{src_esc}" alt="{alt_txt}" loading="lazy"></a>'
        )

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", _repl_img, text)

    # 6. Enlaces [label](url)
    def _repl_link(match: re.Match[str]) -> str:
        label_raw = match.group(1)
        url_raw = match.group(2).strip()
        label_fmt = format_inline(label_raw, store, source_md_dir, docs_dir, copied_log)
        ext_attrs = (
            ' target="_blank" rel="noopener noreferrer"'
            if re.match(r"^https?:", url_raw, flags=re.IGNORECASE)
            else ""
        )
        return store.put(f'<a href="{html.escape(url_raw)}"{ext_attrs}>{label_fmt}</a>')

    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _repl_link, text)

    # 7. Escapar HTML restante en texto plano
    text = html.escape(text, quote=False)

    # 8. Negrita + cursiva, negrita y cursiva (solo fuera de tokens protegidos)
    text = re.sub(r"\*\*\*(.+?)\*\*\*", r"<strong><em>\1</em></strong>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"<em>\1</em>", text)

    return text


def _split_table_row(row_line: str) -> List[str]:
    """Divide una fila de tabla GFM por '|' ignorando pipes dentro de `$...$` o `` `...` ``."""
    stripped = row_line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]

    cells: List[str] = []
    buf: List[str] = []
    in_code = False
    in_math = False
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\" and i + 1 < len(stripped):
            buf.append(ch)
            buf.append(stripped[i + 1])
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
            buf.append(ch)
        elif ch == "$" and not in_code:
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_code and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def _is_table_Divider(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = _split_table_row(s)
    if not cells:
        return False
    return all(bool(re.match(r"^:?-{3,}:?$", c)) for c in cells)


def _parse_alignments(divider_line: str) -> List[str]:
    aligns: List[str] = []
    for c in _split_table_row(divider_line):
        if c.startswith(":") and c.endswith(":"):
            aligns.append("center")
        elif c.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def render_table(
    lines: List[str],
    store: ProtectedStore,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
) -> str:
    """Convierte una tabla GFM en HTML responsivo con alineación por columna."""
    headers = _split_table_row(lines[0])
    aligns = _parse_alignments(lines[1])
    while len(aligns) < len(headers):
        aligns.append("left")

    th_cells = [
        f'<th style="text-align:{aligns[idx]}">'
        f"{format_inline(h, store, source_md_dir, docs_dir, copied_log)}</th>"
        for idx, h in enumerate(headers)
    ]
    body_rows: List[str] = []
    for raw_row in lines[2:]:
        if not raw_row.strip():
            continue
        cells = _split_table_row(raw_row)
        while len(cells) < len(headers):
            cells.append("")
        td_cells = [
            f'<td style="text-align:{aligns[idx]}">'
            f"{format_inline(cells[idx], store, source_md_dir, docs_dir, copied_log)}</td>"
            for idx in range(len(headers))
        ]
        body_rows.append("<tr>" + "".join(td_cells) + "</tr>")

    return (
        '<div class="table-wrapper">\n'
        '  <table class="report-table">\n'
        "    <thead><tr>" + "".join(th_cells) + "</tr></thead>\n"
        "    <tbody>\n      " + "\n      ".join(body_rows) + "\n    </tbody>\n"
        "  </table>\n"
        "</div>"
    )


def render_list(
    lines: List[str],
    store: ProtectedStore,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
) -> str:
    """Renderiza listas ordenadas y no ordenadas con soporte de sub-ítems indentados."""
    item_re = re.compile(r"^(\s*)([-*]|\d+\.)\s+(.*)$")
    parsed: List[Tuple[int, str, List[str]]] = []

    for ln in lines:
        m = item_re.match(ln)
        if m:
            indent = len(m.group(1).replace("\t", "    "))
            kind = "ol" if m.group(2).endswith(".") else "ul"
            parsed.append((indent, kind, [m.group(3).strip()]))
        elif parsed:
            parsed[-1][2].append(ln.strip())

    def _build_level(start_idx: int, base_indent: int) -> Tuple[str, int]:
        if start_idx >= len(parsed):
            return "", start_idx
        tag = parsed[start_idx][1]
        out_items: List[str] = []
        idx = start_idx
        while idx < len(parsed):
            ind, knd, text_parts = parsed[idx]
            if ind < base_indent:
                break
            if ind == base_indent and knd != tag and out_items:
                break
            body_html = format_inline(
                " ".join(text_parts), store, source_md_dir, docs_dir, copied_log
            )
            idx += 1
            nested_html = ""
            if idx < len(parsed) and parsed[idx][0] > base_indent:
                nested_html, idx = _build_level(idx, parsed[idx][0])
            out_items.append(f"<li>{body_html}{nested_html}</li>")
        return f"<{tag}>\n" + "\n".join(out_items) + f"\n</{tag}>", idx

    if not parsed:
        return ""
    html_out, _ = _build_level(0, parsed[0][0])
    return html_out


def render_blockquote_or_alert(
    lines: List[str],
    store: ProtectedStore,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
) -> str:
    """Convierte citas ``> ...`` y alertas GitHub ``> [!NOTE|IMPORTANT|WARNING]``."""
    stripped = [re.sub(r"^\s*>\s?", "", ln) for ln in lines]
    first = stripped[0].strip() if stripped else ""
    alert_match = re.match(
        r"^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*(.*)$", first, flags=re.IGNORECASE
    )

    alert_meta = {
        "NOTE": ("callout-note", "Nota Informativa"),
        "TIP": ("callout-tip", "Recomendación Práctica"),
        "IMPORTANT": ("callout-important", "Importante"),
        "WARNING": ("callout-warning", "Alerta de Auditoría / Artefacto Pendiente"),
        "CAUTION": ("callout-caution", "Precaución Crítica"),
    }

    if alert_match:
        kind = alert_match.group(1).upper()
        rest_first = alert_match.group(2).strip()
        css_cls, default_title = alert_meta[kind]
        body_lines = ([rest_first] if rest_first else []) + stripped[1:]
        inner_html = compile_markdown_blocks(
            "\n".join(body_lines),
            store=store,
            source_md_dir=source_md_dir,
            docs_dir=docs_dir,
            copied_log=copied_log,
            toc=None,
            used_slugs={},
        )
        return (
            f'<aside class="callout {css_cls}" role="note">\n'
            f'  <div class="callout-title">{default_title}</div>\n'
            f'  <div class="callout-body">{inner_html}</div>\n'
            f"</aside>"
        )

    inner_html = compile_markdown_blocks(
        "\n".join(stripped),
        store=store,
        source_md_dir=source_md_dir,
        docs_dir=docs_dir,
        copied_log=copied_log,
        toc=None,
        used_slugs={},
    )
    return f'<blockquote class="editorial-quote">{inner_html}</blockquote>'


def compile_markdown_blocks(
    md_text: str,
    store: ProtectedStore,
    source_md_dir: Path,
    docs_dir: Path,
    copied_log: List[Tuple[Path, Path]],
    toc: Optional[List[TocEntry]],
    used_slugs: Dict[str, int],
) -> str:
    """Compila bloques Markdown a HTML preservando código vallado y bloques ``$$...$$``."""
    # 1. Proteger bloques de código ```lang ... ``` antes de dividir por líneas
    def _protect_fenced_code(match: re.Match[str]) -> str:
        lang = (match.group(1) or "").strip()
        code_body = html.escape(match.group(2).rstrip("\n"), quote=False)
        lang_badge = (
            f'<div class="code-header"><span>{html.escape(lang)}</span></div>' if lang else ""
        )
        cls_attr = f' class="language-{html.escape(lang)}"' if lang else ""
        rendered = (
            f'<div class="code-block">{lang_badge}<pre><code{cls_attr}>{code_body}</code></pre></div>'
        )
        return "\n\n" + store.put(rendered) + "\n\n"

    md_text = re.sub(
        r"^```([a-zA-Z0-9_+-]*)\s*\n(.*?)^```\s*$",
        _protect_fenced_code,
        md_text,
        flags=re.MULTILINE | re.DOTALL,
    )

    # 2. Proteger bloques de ecuaciones de despliegue $$ ... $$ (una o múltiples líneas)
    def _protect_display_math(match: re.Match[str]) -> str:
        latex_raw = match.group(1).strip()
        latex_safe = html.escape(latex_raw, quote=False)
        rendered = f'<div class="math-block">\n$$\n{latex_safe}\n$$\n</div>'
        return "\n\n" + store.put(rendered) + "\n\n"

    md_text = re.sub(r"\$\$(.+?)\$\$", _protect_display_math, md_text, flags=re.DOTALL)

    lines = md_text.splitlines()
    n = len(lines)
    i = 0
    html_blocks: List[str] = []

    img_line_re = re.compile(r"^\s*!\[([^\]]*)\]\(([^)]+)\)\s*$")
    heading_re = re.compile(r"^(#{1,6})\s+(.*)$")
    hr_re = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
    list_start_re = re.compile(r"^\s*([-*]|\d+\.)\s+")

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Token protegido de bloque completo
        if re.match(r"^@@PROTECTEDTOKEN\d{6}@@$", stripped):
            html_blocks.append(stripped)
            i += 1
            continue

        # Línea divisoria horizontal
        if hr_re.match(stripped):
            html_blocks.append('<hr class="section-divider">')
            i += 1
            continue

        # Encabezados # .. ######
        hm = heading_re.match(line)
        if hm:
            level = len(hm.group(1))
            raw_title = hm.group(2).strip()
            slug = slugify(raw_title, used_slugs)
            title_html = format_inline(raw_title, store, source_md_dir, docs_dir, copied_log)
            title_plain = re.sub(r"<[^>]+>", "", store.restore(title_html))
            if toc is not None and level in (2, 3):
                toc.append(
                    TocEntry(
                        level=level,
                        title_html=store.restore(title_html),
                        title_plain=title_plain,
                        slug=slug,
                    )
                )
            anchor = (
                f'<a class="heading-anchor" href="#{slug}" aria-label="Enlace a sección">#</a>'
                if level >= 2
                else ""
            )
            html_blocks.append(f'<h{level} id="{slug}">{title_html}{anchor}</h{level}>')
            i += 1
            continue

        # Citas y alertas GitHub > ...
        if stripped.startswith(">"):
            q_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i])
                i += 1
            html_blocks.append(
                render_blockquote_or_alert(q_lines, store, source_md_dir, docs_dir, copied_log)
            )
            continue

        # Tablas GFM
        if "|" in line and (i + 1 < n) and _is_table_Divider(lines[i + 1]):
            t_lines = [lines[i], lines[i + 1]]
            i += 2
            while i < n and lines[i].strip() and "|" in lines[i]:
                t_lines.append(lines[i])
                i += 1
            html_blocks.append(
                render_table(t_lines, store, source_md_dir, docs_dir, copied_log)
            )
            continue

        # Figuras ![alt](src) con pie de foto opcional inmediatamente debajo
        im = img_line_re.match(line)
        if im:
            alt_raw = im.group(1).strip()
            rewritten = copy_and_rewrite_image(im.group(2), source_md_dir, docs_dir, copied_log)
            i += 1
            caption_lines: List[str] = []
            # Saltar a lo sumo 1 línea en blanco si la siguiente empieza con **Figura / *Figura
            probe = i
            if probe < n and not lines[probe].strip():
                if probe + 1 < n and re.match(
                    r"^\*{1,2}Figura\s+", lines[probe + 1].strip()
                ):
                    probe += 1
            if probe < n and re.match(r"^\*{1,2}Figura\s+", lines[probe].strip()):
                i = probe
                while i < n and lines[i].strip():
                    caption_lines.append(lines[i].strip())
                    i += 1
            caption_html = (
                f"<figcaption>{format_inline(' '.join(caption_lines), store, source_md_dir, docs_dir, copied_log)}</figcaption>"
                if caption_lines
                else (f"<figcaption>{html.escape(alt_raw)}</figcaption>" if alt_raw else "")
            )
            src_esc = html.escape(rewritten)
            alt_esc = html.escape(alt_raw)
            html_blocks.append(
                f'<figure class="report-figure">\n'
                f'  <a href="{src_esc}" target="_blank" rel="noopener" title="Ver figura en alta resolución">\n'
                f'    <img src="{src_esc}" alt="{alt_esc}" loading="lazy">\n'
                f"  </a>\n"
                f"  {caption_html}\n"
                f"</figure>"
            )
            continue

        # Listas ordenadas / no ordenadas
        if list_start_re.match(line):
            l_lines: List[str] = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    # Si tras una línea vacía continúa otro ítem indentado, terminar bloque actual
                    break
                if (
                    list_start_re.match(cur)
                    or cur.startswith("  ")
                    or cur.startswith("\t")
                ):
                    l_lines.append(cur)
                    i += 1
                else:
                    break
            html_blocks.append(render_list(l_lines, store, source_md_dir, docs_dir, copied_log))
            continue

        # Párrafo estándar (incluyendo títulos de tabla o notas de fuente)
        p_lines: List[str] = []
        while i < n:
            cur = lines[i]
            cur_s = cur.strip()
            if (
                not cur_s
                or re.match(r"^@@PROTECTEDTOKEN\d{6}@@$", cur_s)
                or hr_re.match(cur_s)
                or heading_re.match(cur)
                or cur_s.startswith(">")
                or img_line_re.match(cur)
                or list_start_re.match(cur)
                or ("|" in cur and (i + 1 < n) and _is_table_Divider(lines[i + 1]))
            ):
                break
            p_lines.append(cur_s)
            i += 1

        joined_p = " ".join(p_lines)
        p_cls = ""
        if re.match(r"^\*\*Tabla\s+\d+\.\d+", joined_p):
            p_cls = ' class="table-caption"'
        elif re.match(r"^\*Fuente:", joined_p):
            p_cls = ' class="source-caption"'
        html_blocks.append(
            f"<p{p_cls}>{format_inline(joined_p, store, source_md_dir, docs_dir, copied_log)}</p>"
        )

    return "\n\n".join(html_blocks)


def build_toc_html(toc: List[TocEntry]) -> Tuple[str, str]:
    """Construye la lista HTML del TOC lateral y la barra rápida de secciones clave."""
    items_html: List[str] = []
    quick_links: List[str] = []

    highlight_keywords = (
        ("fundamentacion-matematica", "Matemática Común"),
        ("modulo-1", "Módulo 1"),
        ("modulo-2", "Módulo 2"),
        ("modulo-3", "Módulo 3"),
        ("etica", "Ética"),
        ("uso-de-herramientas-de-inteligencia-artificial", "Uso de IA"),
        ("caceria-de-la-alucinacion", "Cacería de la Alucinación"),
        ("referencias-bibliograficas", "Bibliografía APA 7"),
    )

    for entry in toc:
        cls = "toc-h2" if entry.level == 2 else "toc-h3"
        badge = ""
        if entry.level == 2:
            if "inteligencia-artificial" in entry.slug:
                badge = ' <span class="toc-tag">IA</span>'
            elif "alucinacion" in entry.slug:
                badge = ' <span class="toc-tag toc-tag-warn">Auditoría</span>'
        toc_label = re.sub(r"</?a[^>]*>", "", entry.title_html)
        items_html.append(
            f'<li class="{cls}"><a href="#{entry.slug}">{toc_label}{badge}</a></li>'
        )

        if entry.level == 2:
            for key_sub, short_label in highlight_keywords:
                if key_sub in entry.slug:
                    pill_cls = (
                        "nav-pill nav-pill-accent"
                        if ("inteligencia-artificial" in entry.slug or "alucinacion" in entry.slug)
                        else "nav-pill"
                    )
                    quick_links.append(
                        f'<a class="{pill_cls}" href="#{entry.slug}">{html.escape(short_label)}</a>'
                    )
                    break

    return "\n".join(items_html), "\n".join(quick_links)


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Trabajo 3 — Redes Neuronales para Series de Tiempo, Imágenes y Recomendación (RN-T3)</title>
  <meta name="description" content="Reporte técnico reproducible del Sistema Integrado de Transporte Inteligente (M1 Demanda, M2 Conducción Distractiva, M3 Recomendación Turística) — UNAL Facultad de Minas 2026-02.">

  <!-- Configuración de MathJax 3 para ecuaciones inline ($...$) y en bloque ($$...$$) -->
  <script>
    window.MathJax = {{
      tex: {{
        inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
        displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
        processEscapes: true,
        tags: 'none'
      }},
      options: {{
        skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
      }}
    }};
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

  <style>
    :root {{
      --bg-page: #f8fafc;
      --bg-surface: #ffffff;
      --bg-subtle: #f1f5f9;
      --text-main: #0f172a;
      --text-muted: #475569;
      --border-light: #e2e8f0;
      --brand-primary: #0f4c81;
      --brand-secondary: #1d4ed8;
      --brand-accent: #0d9488;
      --warn-bg: #fffbeb;
      --warn-border: #d97706;
      --note-bg: #eff6ff;
      --note-border: #2563eb;
      --imp-bg: #f0fdf4;
      --imp-border: #059669;
      --code-bg: #0f172a;
      --code-fg: #e2e8f0;
      --shadow-sm: 0 1px 3px rgba(15, 23, 42, 0.06);
      --shadow-md: 0 6px 20px rgba(15, 23, 42, 0.07);
    }}

    * {{
      box-sizing: border-box;
    }}

    html {{
      scroll-behavior: smooth;
      font-size: 16px;
    }}

    body {{
      margin: 0;
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
      color: var(--text-main);
      background-color: var(--bg-page);
      line-height: 1.72;
      -webkit-font-smoothing: antialiased;
    }}

    .progress-bar {{
      position: fixed;
      top: 0;
      left: 0;
      height: 3px;
      width: 0%;
      background: linear-gradient(90deg, var(--brand-primary), var(--brand-accent));
      z-index: 1000;
      transition: width 0.08s linear;
    }}

    .top-banner {{
      background: linear-gradient(135deg, #0b2545 0%, #0f4c81 62%, #136f63 100%);
      color: #ffffff;
      padding: 2.4rem 1.5rem 1.8rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }}

    .top-banner-inner {{
      max-width: 1340px;
      margin: 0 auto;
    }}

    .uni-badge {{
      display: inline-block;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      background: rgba(255, 255, 255, 0.14);
      padding: 0.28rem 0.75rem;
      border-radius: 999px;
      margin-bottom: 0.75rem;
    }}

    .top-banner h1 {{
      margin: 0 0 0.55rem;
      font-size: clamp(1.45rem, 2.6vw, 2.15rem);
      line-height: 1.25;
      font-weight: 800;
      letter-spacing: -0.015em;
    }}

    .top-banner p {{
      margin: 0 0 1.15rem;
      color: rgba(255, 255, 255, 0.88);
      max-width: 900px;
      font-size: 0.98rem;
    }}

    .quick-nav {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.45rem;
    }}

    .nav-pill {{
      display: inline-block;
      color: #ffffff;
      text-decoration: none;
      font-size: 0.81rem;
      font-weight: 600;
      padding: 0.32rem 0.78rem;
      border-radius: 999px;
      background: rgba(255, 255, 255, 0.13);
      border: 1px solid rgba(255, 255, 255, 0.22);
      transition: background 0.15s ease, transform 0.15s ease;
    }}

    .nav-pill:hover {{
      background: rgba(255, 255, 255, 0.25);
      transform: translateY(-1px);
    }}

    .nav-pill-accent {{
      background: rgba(250, 204, 21, 0.22);
      border-color: rgba(250, 204, 21, 0.55);
      color: #fef9c3;
    }}

    .layout-shell {{
      max-width: 1340px;
      margin: 0 auto;
      padding: 2rem 1.25rem 4rem;
      display: grid;
      grid-template-columns: 300px minmax(0, 1fr);
      gap: 2.2rem;
      align-items: start;
    }}

    /* TOC lateral fijo en escritorio */
    .toc-sidebar {{
      position: sticky;
      top: 1.25rem;
      max-height: calc(100vh - 2.5rem);
      overflow-y: auto;
      background: var(--bg-surface);
      border: 1px solid var(--border-light);
      border-radius: 12px;
      padding: 1.1rem 1rem;
      box-shadow: var(--shadow-sm);
    }}

    .toc-header {{
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 0.65rem;
      padding-bottom: 0.45rem;
      border-bottom: 1px solid var(--border-light);
    }}

    .toc-list {{
      list-style: none;
      margin: 0;
      padding: 0;
      font-size: 0.84rem;
      line-height: 1.4;
    }}

    .toc-list li {{
      margin: 0.18rem 0;
    }}

    .toc-list a {{
      display: block;
      text-decoration: none;
      color: var(--text-muted);
      padding: 0.28rem 0.5rem;
      border-radius: 6px;
      border-left: 2px solid transparent;
      transition: all 0.12s ease;
    }}

    .toc-list a:hover,
    .toc-list a.active {{
      color: var(--brand-primary);
      background: var(--bg-subtle);
      border-left-color: var(--brand-primary);
      font-weight: 600;
    }}

    .toc-h2 > a {{
      font-weight: 600;
      color: var(--text-main);
      margin-top: 0.35rem;
    }}

    .toc-h3 > a {{
      padding-left: 1.15rem;
      font-size: 0.80rem;
    }}

    .toc-tag {{
      display: inline-block;
      font-size: 0.67rem;
      font-weight: 700;
      padding: 0.05rem 0.38rem;
      border-radius: 4px;
      background: #dbeafe;
      color: #1e40af;
      vertical-align: middle;
    }}

    .toc-tag-warn {{
      background: #fef3c7;
      color: #92400e;
    }}

    /* TOC colapsable en móvil */
    .mobile-toc {{
      display: none;
      background: var(--bg-surface);
      border: 1px solid var(--border-light);
      border-radius: 10px;
      padding: 0.75rem 1rem;
      margin-bottom: 1.25rem;
      box-shadow: var(--shadow-sm);
    }}

    .mobile-toc summary {{
      font-weight: 700;
      font-size: 0.92rem;
      color: var(--brand-primary);
      cursor: pointer;
    }}

    /* Contenido principal del artículo */
    .article-card {{
      background: var(--bg-surface);
      border: 1px solid var(--border-light);
      border-radius: 14px;
      padding: clamp(1.35rem, 3.5vw, 3rem);
      box-shadow: var(--shadow-md);
      min-width: 0;
    }}

    .article-card > h1:first-child {{
      margin-top: 0;
      font-size: clamp(1.55rem, 2.5vw, 2.05rem);
      line-height: 1.28;
      color: #0b2545;
      border-bottom: 2px solid var(--border-light);
      padding-bottom: 0.85rem;
    }}

    .article-card h2 {{
      margin-top: 2.8rem;
      margin-bottom: 1rem;
      padding-bottom: 0.45rem;
      border-bottom: 2px solid #cbd5e1;
      font-size: 1.48rem;
      line-height: 1.32;
      color: #0b2545;
      scroll-margin-top: 1.2rem;
    }}

    .article-card h3 {{
      margin-top: 2rem;
      margin-bottom: 0.75rem;
      font-size: 1.18rem;
      line-height: 1.38;
      color: var(--brand-primary);
      scroll-margin-top: 1.2rem;
    }}

    .article-card h4 {{
      margin-top: 1.5rem;
      margin-bottom: 0.55rem;
      font-size: 1.03rem;
      color: #1e293b;
    }}

    .heading-anchor {{
      margin-left: 0.45rem;
      font-size: 0.85em;
      color: #94a3b8;
      text-decoration: none;
      opacity: 0;
      transition: opacity 0.15s ease;
    }}

    h2:hover .heading-anchor,
    h3:hover .heading-anchor,
    h4:hover .heading-anchor {{
      opacity: 1;
    }}

    p {{
      margin: 0.85rem 0;
    }}

    ul, ol {{
      margin: 0.75rem 0 1rem;
      padding-left: 1.5rem;
    }}

    li {{
      margin: 0.35rem 0;
    }}

    a {{
      color: var(--brand-secondary);
      text-decoration-thickness: 1px;
      text-underline-offset: 2px;
    }}

    a:hover {{
      color: var(--brand-primary);
    }}

    code {{
      font-family: "JetBrains Mono", "Fira Code", Consolas, "Liberation Mono", Menlo, monospace;
      font-size: 0.86em;
      background: var(--bg-subtle);
      color: #0f172a;
      padding: 0.14rem 0.38rem;
      border-radius: 5px;
      border: 1px solid #e2e8f0;
    }}

    .pending-pill {{
      display: inline-block;
      font-family: "JetBrains Mono", Consolas, monospace;
      font-size: 0.82em;
      background: #fef3c7;
      color: #92400e;
      border: 1px dashed #d97706;
      padding: 0.12rem 0.48rem;
      border-radius: 6px;
      font-weight: 600;
    }}

    .code-block {{
      margin: 1.25rem 0;
      border-radius: 10px;
      overflow: hidden;
      background: var(--code-bg);
      box-shadow: var(--shadow-sm);
    }}

    .code-header {{
      background: #1e293b;
      color: #94a3b8;
      font-size: 0.74rem;
      font-family: Consolas, monospace;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 0.38rem 0.95rem;
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    }}

    .code-block pre {{
      margin: 0;
      padding: 1rem 1.15rem;
      overflow-x: auto;
      color: var(--code-fg);
      font-size: 0.86rem;
      line-height: 1.55;
    }}

    .code-block pre code {{
      background: transparent;
      color: inherit;
      border: none;
      padding: 0;
      font-size: inherit;
    }}

    .math-block {{
      margin: 1.15rem 0;
      padding: 0.65rem 0.9rem;
      overflow-x: auto;
      background: #f8fafc;
      border-left: 3px solid var(--brand-primary);
      border-radius: 0 8px 8px 0;
    }}

    /* Tablas responsivas */
    .table-caption {{
      margin-top: 1.6rem;
      margin-bottom: 0.45rem;
      font-size: 0.94rem;
      color: #0f172a;
    }}

    .source-caption {{
      margin-top: 0.35rem;
      margin-bottom: 1.4rem;
      font-size: 0.82rem;
      color: var(--text-muted);
    }}

    .table-wrapper {{
      width: 100%;
      overflow-x: auto;
      margin: 0.65rem 0 0.45rem;
      border: 1px solid var(--border-light);
      border-radius: 10px;
      box-shadow: var(--shadow-sm);
    }}

    .report-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
      line-height: 1.45;
      background: var(--bg-surface);
    }}

    .report-table thead th {{
      background: #0f2942;
      color: #ffffff;
      font-weight: 600;
      padding: 0.65rem 0.75rem;
      border-bottom: 2px solid #0b1f33;
      white-space: nowrap;
    }}

    .report-table tbody td {{
      padding: 0.55rem 0.75rem;
      border-bottom: 1px solid var(--border-light);
      vertical-align: top;
    }}

    .report-table tbody tr:nth-child(even) {{
      background: #f8fafc;
    }}

    .report-table tbody tr:hover {{
      background: #eff6ff;
    }}

    /* Figuras centradas con pie estilizado */
    .report-figure {{
      margin: 1.85rem auto;
      padding: 1rem;
      background: #f8fafc;
      border: 1px solid var(--border-light);
      border-radius: 12px;
      text-align: center;
    }}

    .report-figure img {{
      max-width: 100%;
      height: auto;
      border-radius: 6px;
      box-shadow: 0 2px 10px rgba(15, 23, 42, 0.08);
      transition: transform 0.18s ease;
    }}

    .report-figure a:hover img {{
      transform: scale(1.008);
    }}

    .report-figure figcaption {{
      margin-top: 0.8rem;
      font-size: 0.86rem;
      line-height: 1.52;
      color: var(--text-muted);
      text-align: left;
      padding: 0 0.35rem;
    }}

    /* Citas y cajas destacadas de alerta */
    .editorial-quote {{
      margin: 1.25rem 0;
      padding: 0.95rem 1.25rem;
      background: var(--bg-subtle);
      border-left: 4px solid var(--brand-primary);
      border-radius: 0 10px 10px 0;
    }}

    .editorial-quote p:first-child {{
      margin-top: 0;
    }}

    .editorial-quote p:last-child {{
      margin-bottom: 0;
    }}

    .callout {{
      margin: 1.4rem 0;
      padding: 1rem 1.2rem;
      border-radius: 10px;
      border-left: 5px solid var(--note-border);
      background: var(--note-bg);
    }}

    .callout-title {{
      font-weight: 700;
      font-size: 0.88rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      margin-bottom: 0.35rem;
    }}

    .callout-body p:first-child {{
      margin-top: 0;
    }}

    .callout-body p:last-child {{
      margin-bottom: 0;
    }}

    .callout-note, .callout-tip {{
      background: var(--note-bg);
      border-left-color: var(--note-border);
    }}
    .callout-note .callout-title, .callout-tip .callout-title {{
      color: #1d4ed8;
    }}

    .callout-important {{
      background: var(--imp-bg);
      border-left-color: var(--imp-border);
    }}
    .callout-important .callout-title {{
      color: #047857;
    }}

    .callout-warning, .callout-caution {{
      background: var(--warn-bg);
      border-left-color: var(--warn-border);
    }}
    .callout-warning .callout-title, .callout-caution .callout-title {{
      color: #b45309;
    }}

    .section-divider {{
      border: 0;
      height: 1px;
      background: linear-gradient(90deg, transparent, #cbd5e1, transparent);
      margin: 2.5rem 0;
    }}

    /* Lista bibliográfica con sangría francesa APA 7 */
    #10-referencias-bibliograficas + ul,
    h2[id*="referencias-bibliograficas"] + ul {{
      list-style: none;
      padding-left: 0;
    }}

    h2[id*="referencias-bibliograficas"] + ul li {{
      padding-left: 2rem;
      text-indent: -2rem;
      margin: 0.65rem 0;
      font-size: 0.92rem;
      word-break: break-word;
    }}

    .page-footer {{
      max-width: 1340px;
      margin: 0 auto;
      padding: 1.5rem 1.25rem 3rem;
      text-align: center;
      font-size: 0.84rem;
      color: var(--text-muted);
    }}

    @media (max-width: 1080px) {{
      .layout-shell {{
        grid-template-columns: 1fr;
        padding-top: 1.25rem;
      }}
      .toc-sidebar {{
        display: none;
      }}
      .mobile-toc {{
        display: block;
        position: sticky;
        top: 0.5rem;
        z-index: 90;
      }}
      .mobile-toc .toc-list {{
        max-height: 55vh;
        overflow-y: auto;
        margin-top: 0.65rem;
      }}
    }}

    @media print {{
      body {{
        background: #ffffff;
      }}
      .toc-sidebar, .mobile-toc, .progress-bar {{
        display: none !important;
      }}
      .layout-shell {{
        display: block;
        padding: 0;
      }}
      .article-card {{
        box-shadow: none;
        border: none;
        padding: 0;
      }}
    }}
  </style>
</head>
<body>
  <div class="progress-bar" id="reading-progress"></div>

  <header class="top-banner">
    <div class="top-banner-inner">
      <div class="uni-badge">Universidad Nacional de Colombia · Facultad de Minas · Semestre 2026-02</div>
      <h1>Sistema Inteligente Integrado para Pronóstico de Demanda, Seguridad Vial y Recomendación</h1>
      <p>Trabajo 03 — Redes neuronales y algoritmos bioinspirados · Reporte técnico reproducible y auditado (Módulos 1, 2 y 3)</p>
      <nav class="quick-nav" aria-label="Accesos directos a secciones principales">
        {quick_links}
      </nav>
    </div>
  </header>

  <div class="layout-shell">
    <aside class="toc-sidebar" aria-label="Tabla de contenidos">
      <div class="toc-header">Contenido del Reporte</div>
      <ul class="toc-list" id="desktop-toc">
        {toc_items}
      </ul>
    </aside>

    <main class="article-card">
      <details class="mobile-toc">
        <summary>Índice de Secciones (tocar para desplegar)</summary>
        <ul class="toc-list" id="mobile-toc-list">
          {toc_items}
        </ul>
      </details>

      {body_html}
    </main>
  </div>

  <footer class="page-footer">
    Generado de forma 100% reproducible mediante <code>python scripts/build_blog.py</code> a partir de <code>reports/reporte_tecnico.md</code> · Proyecto RN-T3 (UNAL Facultad de Minas, 2026-02).
  </footer>

  <script>
    (function () {{
      const bar = document.getElementById('reading-progress');
      const headings = Array.from(document.querySelectorAll('main h2[id], main h3[id]'));
      const tocLinks = Array.from(document.querySelectorAll('#desktop-toc a'));
      const mobileDetails = document.querySelector('.mobile-toc');

      document.querySelectorAll('#mobile-toc-list a').forEach(function (a) {{
        a.addEventListener('click', function () {{
          if (mobileDetails) mobileDetails.removeAttribute('open');
        }});
      }});

      function onScroll() {{
        const docHeight = document.documentElement.scrollHeight - window.innerHeight;
        const pct = docHeight > 0 ? Math.min(100, Math.max(0, (window.scrollY / docHeight) * 100)) : 0;
        if (bar) bar.style.width = pct.toFixed(1) + '%';

        let currentId = headings.length ? headings[0].id : '';
        const offset = window.scrollY + 120;
        for (let i = 0; i < headings.length; i++) {{
          if (headings[i].offsetTop <= offset) {{
            currentId = headings[i].id;
          }} else {{
            break;
          }}
        }}
        tocLinks.forEach(function (link) {{
          const active = link.getAttribute('href') === '#' + currentId;
          link.classList.toggle('active', active);
        }});
      }}

      window.addEventListener('scroll', onScroll, {{ passive: true }});
      onScroll();
    }})();
  </script>
</body>
</html>
"""


def build_blog(source_path: Path = DEFAULT_SOURCE, output_path: Path = DEFAULT_OUTPUT) -> Dict[str, int]:
    """Compila ``source_path`` a ``output_path`` copiando todas las figuras referenciadas."""
    if not source_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo fuente Markdown: {source_path}")

    docs_dir = output_path.parent.resolve()
    docs_dir.mkdir(parents=True, exist_ok=True)
    md_raw = source_path.read_text(encoding="utf-8")

    store = ProtectedStore()
    toc: List[TocEntry] = []
    used_slugs: Dict[str, int] = {}
    copied_log: List[Tuple[Path, Path]] = []

    compiled_blocks = compile_markdown_blocks(
        md_text=md_raw,
        store=store,
        source_md_dir=source_path.parent.resolve(),
        docs_dir=docs_dir,
        copied_log=copied_log,
        toc=toc,
        used_slugs=used_slugs,
    )
    body_html = store.restore(compiled_blocks)
    toc_items_html, quick_links_html = build_toc_html(toc)

    final_html = HTML_TEMPLATE.format(
        quick_links=quick_links_html,
        toc_items=toc_items_html,
        body_html=body_html,
    )
    output_path.write_text(final_html, encoding="utf-8")

    unique_copied = len({dst for _, dst in copied_log})
    print(f"[OK] Reporte leído : {source_path}")
    print(f"[OK] Blog generado : {output_path} ({len(final_html):,} caracteres)")
    print(f"[OK] Secciones TOC : {len(toc)} entradas indexadas")
    print(f"[OK] Figuras       : {unique_copied} archivos copiados y verificados en {docs_dir / 'figures'}")
    return {
        "html_chars": len(final_html),
        "toc_entries": len(toc),
        "copied_figures": unique_copied,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compila reports/reporte_tecnico.md en un blog estático moderno docs/index.html."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Ruta al archivo Markdown fuente (por defecto: reports/reporte_tecnico.md).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Ruta al archivo HTML de salida (por defecto: docs/index.html).",
    )
    args = parser.parse_args(argv)
    build_blog(source_path=args.source.resolve(), output_path=args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
