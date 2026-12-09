# Built-ins
import csv
import datetime as _dt
import json
import logging
import os
import re
import sys
import warnings
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

# Third party libs
import numpy as np
import pandas as pd
from pydantic import BaseModel

log = logging.getLogger('survey.annotate')


# ---------------------------------------------------------------------------
# Structured-output schema
# ---------------------------------------------------------------------------
class AnnotationRow(BaseModel):
    cluster_id: str
    coarse_annotation: str
    medium_annotation: str
    fine_annotation: str


class CitationRow(BaseModel):
    cluster_id: str
    gene: str
    citation_url: str


class AnalysisResponse(BaseModel):
    research_summary: str
    annotations: List[AnnotationRow]
    citations: List[CitationRow]


# ---------------------------------------------------------------------------
# Prompt handling
# ---------------------------------------------------------------------------
PROMPT_FILE = 'annot-prompt.txt'
TISSUE_PLACEHOLDER = '<TISSUE_TYPE>'
NUM_GENES_PLACEHOLDER = '<NUM_GENES>'
NUM_CLUSTERS_PLACEHOLDER = '<NUM_CLUSTERS>'

# Artifacts written by `AnnotPrep.export_artifacts` that are required as input.
ARTIFACT_FILES = (
    'mean_expr_levels.csv',
    'cluster_hierarchy.txt',
    'umap_centroids.csv',
    'cluster_proportions.csv',
)

# The wide cluster x gene matrix is converted to this long/sparse form before
# upload: one row per (cluster, level) listing the genes at that level, with
# 'none' omitted. A wide, mostly-'none' matrix makes the model burn its whole
# output/thinking budget counting columns by index.
LONG_LEVELS_FILE = 'mean_expr_levels_long.csv'
NONE_LEVEL = 'none'
LEVEL_ORDER = ('high', 'medium', 'low')

DEFAULT_MODEL = 'gemini-4-carbon'
DEFAULT_THINKING_LEVEL = 'high'
DEFAULT_SYNTHESIS_THINKING_LEVEL = 'medium'
THINKING_LEVELS = ('minimal', 'low', 'medium', 'high', 'xhigh')

# Batching modes: 'auto' = single call, fall back to batched on MAX_TOKENS;
# 'never' = single call only; 'always' = batched from the start.
BATCH_MODES = ('auto', 'never', 'always')
DEFAULT_BATCH_MODE = 'auto'
DEFAULT_BATCH_SIZE = 8

# Files written to the output directory.
ANNOTS_FILE = 'annots.csv'
CITATIONS_FILE = 'citations.csv'
RESPONSE_FILE = 'response.json'
RUN_INFO_FILE = 'run_info.json'
THOUGHTS_FILE = 'thoughts.md'
SYNTHESIS_THOUGHTS_FILE = 'synthesis_thoughts.md'
BATCH_DIR = 'batches'
LOG_GLOB = 'annotate_*.log'


class MaxTokensError(RuntimeError):
    """The model exhausted its output-token budget before producing an answer."""


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def setup_logging(verbosity: int, log_file: Path) -> None:
    """
    Configure root logging: console at INFO (DEBUG with verbosity >= 1) and a
    file handler at DEBUG so `log_file` records everything (prompt, model,
    uploads, response summary, errors).
    """
    console_level = {0: logging.INFO}.get(verbosity, logging.DEBUG)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)
    root_logger.handlers.clear()

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(console_level)
    console.setFormatter(logging.Formatter('%(levelname)-8s %(message)s'))
    root_logger.addHandler(console)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)-8s %(name)s: %(message)s'))
    root_logger.addHandler(file_handler)

    # The SDK's own loggers (and its vendored httpx/httpcore copies) are
    # chatty at DEBUG (full HTTP headers/payloads).
    for name in ('google_genai', 'httpx', 'httpcore', 'httpx2', 'httpcore2'):
        logging.getLogger(name).setLevel(logging.WARNING)


def default_log_file(outdir: Path) -> Path:
    timestamp = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    return outdir / f'annotate_{timestamp}.log'


def load_prompt_template() -> str:
    """Return the raw prompt template shipped with the package."""
    return resources.files('survey.singlecell').joinpath(PROMPT_FILE).read_text()


def placeholder_context(template: str,
                        placeholder: str = TISSUE_PLACEHOLDER,
                        max_words: int = 10) -> Tuple[str, str]:
    """
    Return the text surrounding `placeholder` in `template`.

    The text before extends back to the previous sentence-ending period (or
    up to `max_words` words), and the text after extends to the next period
    (inclusive) or up to `max_words` words. Context never crosses a paragraph
    (newline) boundary.
    """
    paragraph = next((p for p in template.splitlines() if placeholder in p), None)
    if paragraph is None:
        return '', ''
    words = paragraph.split()
    idx = next(i for i, w in enumerate(words) if placeholder in w)

    before: List[str] = []
    for w in reversed(words[max(0, idx - max_words):idx]):
        if w.endswith('.'):
            break
        before.insert(0, w)

    after: List[str] = []
    for w in words[idx + 1:idx + 1 + max_words]:
        after.append(w)
        if w.endswith('.'):
            break

    # Keep any characters attached to the placeholder token itself (e.g. trailing punctuation)
    token = words[idx]
    pre_attach, post_attach = token.split(placeholder, 1)
    return ' '.join(before) + (' ' if before else '') + pre_attach, post_attach + (' ' if after else '') + ' '.join(after)


def tissue_help_text() -> str:
    """Help text for the TISSUE_TYPE argument, showing where it lands in the prompt."""
    before, after = placeholder_context(load_prompt_template())
    return (
        'Description of the tissue the data came from. It is inserted into the prompt as:\n\n'
        f'    ...{before}{TISSUE_PLACEHOLDER}{after}...\n\n'
        'Write it so the result reads grammatically. It may span multiple sentences, may\n'
        'describe the condition of the tissue (e.g. healthy vs. diseased, treatment, age),\n'
        'and should end with a trailing period. Example:\n'
        '    "mouse spleen. The animals were treated with an anti-CD20 antibody for 2 weeks."'
    )


def count_artifacts(artifact_dir: Path) -> Tuple[int, int]:
    """Return (n_clusters, n_genes) from mean_expr_levels.csv."""
    with open(artifact_dir / ARTIFACT_FILES[0], newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        n_clusters = sum(1 for _ in reader)
    return n_clusters, len(header) - 1


def write_long_levels(wide_csv: Path, out_csv: Path) -> Path:
    """
    Convert the wide cluster x gene levels matrix to long/sparse form.

    Output columns: ``cluster, level, n_genes, genes`` with one row per
    (cluster, level) for each level in ``LEVEL_ORDER`` that has at least one
    gene; ``NONE_LEVEL`` entries are dropped.
    """
    with open(wide_csv, newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        genes = header[1:]
        rows = list(reader)

    with open(out_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['cluster', 'level', 'n_genes', 'genes'])
        for row in rows:
            cluster, levels = row[0], row[1:]
            by_level = {lvl: [] for lvl in LEVEL_ORDER}
            for g, lvl in zip(genes, levels):
                if lvl in by_level:
                    by_level[lvl].append(g)
                elif lvl != NONE_LEVEL:
                    raise ValueError(f'Unexpected expression level {lvl!r} for gene {g} in cluster {cluster}')
            for lvl in LEVEL_ORDER:
                if by_level[lvl]:
                    writer.writerow([cluster, lvl, len(by_level[lvl]), ';'.join(by_level[lvl])])
    return out_csv


def build_prompt(tissue_type: str, n_clusters: int, n_genes: int) -> str:
    template = load_prompt_template()
    return (template
            .replace(TISSUE_PLACEHOLDER, tissue_type)
            .replace(NUM_CLUSTERS_PLACEHOLDER, str(n_clusters))
            .replace(NUM_GENES_PLACEHOLDER, str(n_genes)))


def batch_instructions(cluster_ids: Sequence[str]) -> str:
    ids = ', '.join(cluster_ids)
    return (
        '\n\nIMPORTANT - this is one batch of a larger annotation job. In this response, annotate '
        f'ONLY the following clusters: {ids}. All other clusters in the attached files are provided '
        'purely for context (e.g. to judge transcriptional neighbours, lineage relationships, and '
        'possible doublet partners) and must NOT appear in your annotation or citation rows. '
        'Your research_summary should cover only the clusters annotated in this batch.'
    )


def synthesis_instructions(batch_results: Sequence['AnalysisResponse']) -> str:
    payload = json.dumps([r.model_dump() for r in batch_results], indent=1)
    return (
        '\n\nIMPORTANT - the clusters have already been annotated in several independent batches, '
        'each by a separate analysis that saw all the attached data but focused on a subset of '
        'clusters. The batch results follow as JSON. Your job now is to SYNTHESIZE them into one '
        'final, consistent answer covering ALL clusters:\n'
        '- Harmonize the vocabulary of the coarse and medium annotations so that equivalent cell '
        'types/states use identical labels across batches.\n'
        '- Keep each fine annotation and its citations unless they are inconsistent with the '
        'global picture (e.g. a doublet whose partner lineage is now clear, or two batches reaching '
        'contradictory conclusions); in that case revise and justify in the summary.\n'
        '- Write a single research_summary for the whole dataset.\n'
        '- Output exactly one annotation row per cluster, and carry over the citation rows.\n\n'
        f'Batch results:\n{payload}'
    )


def parse_hierarchy_clades(text: str) -> List[List[str]]:
    """
    Parse the rendered cluster hierarchy into top-level groups.

    Returns one list of leaf cluster IDs per child of ROOT (a top-level leaf
    yields a single-element list), in tree order. Internal nodes are named
    with a leading '.', leaves are the cluster labels.
    """
    groups: List[List[str]] = []
    for line in text.splitlines():
        if not line.strip() or line.strip() == 'ROOT':
            continue
        # anytree's RenderTree prefix is 4 chars per depth level.
        name = line.lstrip('│├└─ ')
        depth = (len(line) - len(name)) // 4
        if depth == 1:
            groups.append([] if name.startswith('.') else [name])
        elif not name.startswith('.'):
            groups[-1].append(name)
    return groups


def make_batches(groups: Sequence[Sequence[str]], batch_size: int) -> List[List[str]]:
    """
    Turn hierarchy groups into batches of at most `batch_size` clusters.

    Clades larger than `batch_size` are split; consecutive small groups are
    packed together so related clusters tend to stay in the same call.
    """
    batches: List[List[str]] = []
    current: List[str] = []
    for g in groups:
        g = list(g)
        if len(g) > batch_size:
            if current:
                batches.append(current)
                current = []
            batches.extend(g[i:i + batch_size] for i in range(0, len(g), batch_size))
            continue
        if current and len(current) + len(g) > batch_size:
            batches.append(current)
            current = []
        current.extend(g)
    if current:
        batches.append(current)
    return batches


# ---------------------------------------------------------------------------
# Model calls
# ---------------------------------------------------------------------------
def _stream_call(client,
                 types,
                 model: str,
                 contents: list,
                 thinking_level: Optional[str],
                 label: str,
                 thoughts_path: Path) -> Tuple[AnalysisResponse, List[str]]:
    """
    One streaming `generate_content` call with structured output.

    Thought-summary parts are logged live (per completed paragraph) and saved
    to `thoughts_path`; answer text is validated into `AnalysisResponse`.
    Returns (parsed, grounding_source_lines). Raises `MaxTokensError` if the
    output budget ran out before any answer was produced.
    """
    config_kwargs = dict(
        tools=[{'google_search': {}}],
        response_mime_type='application/json',
        response_schema=AnalysisResponse,
    )
    if thinking_level is not None:
        config_kwargs['thinking_config'] = types.ThinkingConfig(
            thinking_level=thinking_level.upper(),
            include_thoughts=True,
        )
    log.info('[%s] Querying %s (thinking_level=%s, google_search grounding, JSON schema, streaming) ...',
             label, model, thinking_level)
    stream = client.models.generate_content_stream(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    thought_buf = ''
    thoughts: List[str] = []
    answer_parts: List[str] = []
    last_chunk = None
    grounding = None
    finish_reason = None
    for chunk in stream:
        last_chunk = chunk
        for cand in (chunk.candidates or []):
            if cand.grounding_metadata is not None:
                grounding = cand.grounding_metadata
            if cand.finish_reason is not None:
                finish_reason = cand.finish_reason
            content = cand.content
            for part in ((content.parts if content is not None else None) or []):
                if not part.text:
                    continue
                if part.thought:
                    thought_buf += part.text
                    while '\n\n' in thought_buf:
                        para, thought_buf = thought_buf.split('\n\n', 1)
                        if para.strip():
                            thoughts.append(para.strip())
                            log.info('[%s][thinking] %s', label, para.strip())
                else:
                    answer_parts.append(part.text)
    if thought_buf.strip():
        thoughts.append(thought_buf.strip())
        log.info('[%s][thinking] %s', label, thought_buf.strip())
    reason = getattr(finish_reason, 'name', finish_reason)
    log.info('[%s] Response complete (%d thought summaries, finish_reason=%s)', label, len(thoughts), reason)

    usage = getattr(last_chunk, 'usage_metadata', None)
    if usage is not None:
        log.info('[%s] Token usage: prompt=%s thoughts=%s candidates=%s total=%s', label,
                 getattr(usage, 'prompt_token_count', None),
                 getattr(usage, 'thoughts_token_count', None),
                 getattr(usage, 'candidates_token_count', None),
                 getattr(usage, 'total_token_count', None))

    # Save thoughts before parsing so they survive a failed call.
    if thoughts:
        thoughts_path.parent.mkdir(parents=True, exist_ok=True)
        thoughts_path.write_text(
            f'# Thought summaries [{label}] ({model}, thinking_level={thinking_level})\n\n'
            + '\n\n'.join(thoughts) + '\n', encoding='utf-8')
        log.info('[%s] Wrote %d thought summaries to %s', label, len(thoughts), thoughts_path)

    raw_text = ''.join(answer_parts)
    log.debug('[%s] Raw model reply:\n%s', label, raw_text)
    if not raw_text.strip():
        if reason == 'MAX_TOKENS':
            raise MaxTokensError(
                f'[{label}] The model exhausted its output-token budget (thinking + answer) before '
                'producing an answer.')
        raise RuntimeError(f'[{label}] Model returned no answer text (finish_reason={reason}).')
    try:
        parsed = AnalysisResponse.model_validate_json(raw_text)
    except ValueError:
        if reason == 'MAX_TOKENS':
            raise MaxTokensError(f'[{label}] The answer was truncated by the output-token limit.')
        raise

    chunks = grounding.grounding_chunks if grounding is not None and grounding.grounding_chunks else []
    sources = [f'- {c.web.title}: {c.web.uri}' for c in chunks if c.web is not None]
    return parsed, sources


def _concat_results(results: Sequence[AnalysisResponse]) -> AnalysisResponse:
    """Plain concatenation of batch results (fallback when synthesis is skipped/fails)."""
    return AnalysisResponse(
        research_summary='\n\n'.join(r.research_summary for r in results),
        annotations=[a for r in results for a in r.annotations],
        citations=[c for r in results for c in r.citations],
    )


def _write_outputs(parsed: AnalysisResponse, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    annots_path = outdir / ANNOTS_FILE
    cites_path = outdir / CITATIONS_FILE
    resp_path = outdir / RESPONSE_FILE
    with open(annots_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(AnnotationRow.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump() for row in parsed.annotations)
    with open(cites_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(CitationRow.model_fields))
        writer.writeheader()
        writer.writerows(row.model_dump() for row in parsed.citations)
    resp_path.write_text(parsed.model_dump_json(indent=2), encoding='utf-8')
    log.info('Wrote %d annotations to %s', len(parsed.annotations), annots_path)
    log.info('Wrote %d citations to %s', len(parsed.citations), cites_path)
    log.info('Wrote full model response to %s', resp_path)


def _write_run_info(outdir: Path, info: Dict[str, Any]) -> None:
    """Record run provenance (model, options, prompt, ...) for `AnnoState.from_annot`."""
    try:
        from importlib.metadata import version
        info['survey_version'] = version('survey')
    except Exception:  # noqa: BLE001
        info['survey_version'] = None
    info['log_file'] = next((h.baseFilename for h in logging.getLogger().handlers
                             if isinstance(h, logging.FileHandler)), None)
    path = outdir / RUN_INFO_FILE
    path.write_text(json.dumps(info, indent=2, default=str), encoding='utf-8')
    log.info('Wrote run info to %s', path)


def _run_batched(client, types, model, prompt, uploaded, outdir, batches,
                 thinking_level, synthesis_thinking_level) -> Tuple[AnalysisResponse, List[str]]:
    """Stage 1: one call per batch. Stage 2: synthesis call (falls back to concatenation)."""
    batch_dir = outdir / BATCH_DIR
    batch_dir.mkdir(parents=True, exist_ok=True)
    results: List[AnalysisResponse] = []
    sources: List[str] = []
    for i, ids in enumerate(batches, 1):
        label = f'batch {i}/{len(batches)}'
        log.info('[%s] clusters: %s', label, ', '.join(ids))
        parsed, src = _stream_call(
            client, types, model, [prompt + batch_instructions(ids), *uploaded],
            thinking_level, label, batch_dir / f'batch_{i:02d}_thoughts.md')
        (batch_dir / f'batch_{i:02d}_response.json').write_text(parsed.model_dump_json(indent=2), encoding='utf-8')
        got = {a.cluster_id for a in parsed.annotations}
        extra, missing = got - set(ids), set(ids) - got
        if extra:
            log.warning('[%s] Dropping annotations for clusters outside this batch: %s', label, sorted(extra))
            parsed.annotations = [a for a in parsed.annotations if a.cluster_id in set(ids)]
            parsed.citations = [c for c in parsed.citations if c.cluster_id in set(ids)]
        if missing:
            log.warning('[%s] No annotation returned for clusters: %s', label, sorted(missing))
        log.info('[%s] === Research summary ===\n%s', label, parsed.research_summary)
        results.append(parsed)
        sources.extend(src)

    if synthesis_thinking_level is None or len(results) == 1:
        log.info('Skipping synthesis call; concatenating batch results.')
        return _concat_results(results), sources

    try:
        final, src = _stream_call(
            client, types, model, [prompt + synthesis_instructions(results), *uploaded],
            synthesis_thinking_level, 'synthesis', outdir / SYNTHESIS_THOUGHTS_FILE)
        sources.extend(src)
        expected = {a.cluster_id for r in results for a in r.annotations}
        got = {a.cluster_id for a in final.annotations}
        if got != expected:
            log.warning('Synthesis changed the cluster set (missing=%s, extra=%s); '
                        'falling back to concatenated batch results.',
                        sorted(expected - got), sorted(got - expected))
            return _concat_results(results), sources
        return final, sources
    except MaxTokensError as e:
        log.warning('%s Falling back to concatenated batch results (no harmonization).', e)
        return _concat_results(results), sources


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------
def run_annotation(artifact_dir: Path,
                   tissue_type: str,
                   outdir: Optional[Path] = None,
                   model: str = DEFAULT_MODEL,
                   thinking_level: Optional[str] = DEFAULT_THINKING_LEVEL,
                   synthesis_thinking_level: Optional[str] = DEFAULT_SYNTHESIS_THINKING_LEVEL,
                   batch_mode: str = DEFAULT_BATCH_MODE,
                   batch_size: int = DEFAULT_BATCH_SIZE,
                   dry_run: bool = False) -> Optional[AnalysisResponse]:
    """
    Annotate clusters with Gemini using the artifacts exported by `AnnotPrep`.

    Parameters
    ----------
    artifact_dir : Path
        Directory containing the files in ``ARTIFACT_FILES``.
    tissue_type : str
        Text substituted for ``<TISSUE_TYPE>`` in the prompt.
    outdir : Path, optional
        Where to write ``annots.csv`` / ``citations.csv`` / ``response.json`` /
        ``thoughts.md`` (and ``batches/`` when batched). Defaults to `artifact_dir`.
    model : str
        Gemini model name.
    thinking_level : str, optional
        One of ``THINKING_LEVELS``; reasoning depth for the annotation call(s).
        Thought summaries are streamed to the log as they arrive. ``None``
        sends no thinking config (model default, no summaries).
    synthesis_thinking_level : str, optional
        Reasoning depth for the synthesis call that harmonizes batch results.
        ``None`` skips synthesis and simply concatenates the batches.
    batch_mode : str
        ``'auto'``: one call for all clusters, falling back to batched mode if
        the model exhausts its output-token budget; ``'never'``: single call
        only; ``'always'``: batched from the start.
    batch_size : int
        Maximum clusters per batch. Batches follow the top-level clades of the
        cluster hierarchy where possible.
    dry_run : bool
        If True, log the filled-in prompt, file list and batch plan and return
        without calling the API.

    Returns
    -------
    AnalysisResponse or None

    Notes
    -----
    Thinking tokens count against the per-call output limit (~64K), which is
    separate from the input context. The number of clusters is the main
    driver of thinking volume, so large datasets are run in batches (each with
    its own output budget) followed by a synthesis call.
    """
    artifact_dir = Path(artifact_dir)
    outdir = Path(outdir) if outdir is not None else artifact_dir
    for name, lvl in (('thinking_level', thinking_level),
                      ('synthesis_thinking_level', synthesis_thinking_level)):
        if lvl is not None and lvl.lower() not in THINKING_LEVELS:
            raise ValueError(f'{name} must be one of {THINKING_LEVELS}, got {lvl!r}')
    if batch_mode not in BATCH_MODES:
        raise ValueError(f'batch_mode must be one of {BATCH_MODES}, got {batch_mode!r}')
    if batch_size < 1:
        raise ValueError('batch_size must be >= 1')

    log.info('Run started %s', _dt.datetime.now().isoformat())
    log.info('artifact_dir=%s', artifact_dir.resolve())
    log.info('outdir=%s', outdir.resolve())
    log.info('options: model=%s thinking_level=%s synthesis_thinking_level=%s batch_mode=%s '
             'batch_size=%d dry_run=%s', model, thinking_level, synthesis_thinking_level,
             batch_mode, batch_size, dry_run)
    log.info('tissue_type=%r', tissue_type)

    missing = [f for f in ARTIFACT_FILES if not (artifact_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f'Missing artifact file(s) in {artifact_dir}: {missing}')

    n_clusters, n_genes = count_artifacts(artifact_dir)
    log.info('Artifacts describe %d clusters x %d genes', n_clusters, n_genes)
    prompt = build_prompt(tissue_type, n_clusters, n_genes)
    log.debug('Prompt sent to model:\n%s', prompt)

    groups = parse_hierarchy_clades((artifact_dir / 'cluster_hierarchy.txt').read_text())
    batches = make_batches(groups, batch_size)
    log.info('Batch plan if batched (%d batches, max %d clusters each): %s',
             len(batches), batch_size, ' | '.join(','.join(b) for b in batches))

    outdir.mkdir(parents=True, exist_ok=True)
    long_csv = write_long_levels(artifact_dir / ARTIFACT_FILES[0], outdir / LONG_LEVELS_FILE)
    log.info('Wrote long-format expression levels to %s', long_csv)
    upload_paths = [long_csv, *(artifact_dir / f for f in ARTIFACT_FILES[1:])]

    if dry_run:
        log.info('Dry run: prompt follows\n%s', prompt)
        log.info('Dry run: files that would be uploaded:\n%s',
                 '\n'.join(str(p) for p in upload_paths))
        log.info('Dry run complete, nothing sent to the API.')
        return None

    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        raise EnvironmentError('GEMINI_API_KEY environment variable is not set.')

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    uploaded = []
    try:
        for path in upload_paths:
            log.info('Uploading %s ...', path)
            uf = client.files.upload(file=path)
            log.debug('Uploaded %s -> %s', path, getattr(uf, 'name', uf))
            uploaded.append(uf)

        parsed = None
        batched = False
        sources: List[str] = []
        if batch_mode in ('auto', 'never'):
            try:
                parsed, sources = _stream_call(
                    client, types, model, [prompt, *uploaded],
                    thinking_level, 'single', outdir / THOUGHTS_FILE)
            except MaxTokensError as e:
                if batch_mode == 'never':
                    raise RuntimeError(
                        f'{e} Re-run with --batch-mode auto/always, or a lower --thinking-level.') from e
                log.warning('%s Falling back to batched mode (%d batches).', e, len(batches))
        if parsed is None:
            batched = True
            parsed, sources = _run_batched(
                client, types, model, prompt, uploaded, outdir, batches,
                thinking_level, synthesis_thinking_level)

        log.info('=== Research summary ===\n%s', parsed.research_summary)
        sources = list(dict.fromkeys(sources))  # de-duplicate, keep order
        log.info('=== Grounding sources (%d) ===\n%s',
                 len(sources), '\n'.join(sources) if sources else '(none returned)')
        _write_outputs(parsed, outdir)
        _write_run_info(outdir, dict(
            timestamp=_dt.datetime.now().isoformat(),
            command=' '.join(sys.argv),
            model=model,
            thinking_level=thinking_level,
            synthesis_thinking_level=synthesis_thinking_level,
            batch_mode=batch_mode,
            batch_size=batch_size,
            batched=batched,
            batches=batches if batched else None,
            tissue_type=tissue_type,
            n_clusters=n_clusters,
            n_genes=n_genes,
            artifact_dir=str(artifact_dir.resolve()),
            outdir=str(outdir.resolve()),
            prompt=prompt,
            grounding_sources=sources,
        ))
        return parsed

    except Exception:
        log.exception('Annotation failed')
        raise

    finally:
        for uf in uploaded:
            try:
                client.files.delete(name=uf.name)
                log.debug('Deleted uploaded file %s', uf.name)
            except Exception as e:  # noqa: BLE001 - best-effort cleanup
                log.warning('Failed to delete uploaded file %s: %s', uf.name, e)


# ---------------------------------------------------------------------------
# Label pre-processing: parenthetical marker lists
# ---------------------------------------------------------------------------
# Gemini likes to append the supporting genes to the fine label, e.g.
# "Mitotic (G2/M phase) B16 melanoma cell (Cenpa+ Ccnb2+ Birc5+)". We strip
# gene-list parentheticals (keeping descriptive ones like "(G2/M phase)") and
# record the genes separately as `Annotation.markers`.
_MODIFIER_RE = re.compile(
    r'-(high|hi|medium|med|intermediate|int|low|lo|dim|bright|neg(?:ative)?|pos(?:itive)?)$', re.I)
# Fallback heuristic (no gene universe available): mouse-style symbol, e.g. Cenpa, H2-Ab1, S100a9.
_GENE_TOKEN_RE = re.compile(r'^[A-Z][A-Za-z0-9]*[a-z0-9][A-Za-z0-9.-]*$')
_PAREN_RE = re.compile(r' ?\(([^()]*)\)')


def _split_alternates(token: str) -> List[str]:
    """
    Expand slash-joined gene shorthands into individual symbols.

    'Gbp2/5/6' -> ['Gbp2', 'Gbp5', 'Gbp6']; 'Hba-a1/a2' -> ['Hba-a1', 'Hba-a2'];
    'Vegfa/Bnip3' -> ['Vegfa', 'Bnip3'].
    """
    parts = [p for p in token.split('/') if p]
    if not parts:
        return []
    first = parts[0]
    out = [first]
    for alt in parts[1:]:
        if alt[0].isupper() or len(alt) >= len(first):
            out.append(alt)
        else:
            out.append(first[:len(first) - len(alt)] + alt)
    return out


def _gene_universe(genes: Optional[Iterable[str]]) -> Optional[Tuple[Set[str], Set[str]]]:
    if genes is None:
        return None
    genes = {str(g) for g in genes}
    return genes, {g.lower() for g in genes}


def _is_gene_token(base: str, universe: Optional[Tuple[Set[str], Set[str]]]) -> bool:
    """
    True if `base` (modifiers already stripped) looks like a gene.

    With a universe: exact (case-insensitive) match, or a case-sensitive prefix
    of a known gene (so 'C1q' matches C1qa/C1qb, 'Hist1h' matches Hist1h2ab, but
    'TAM' does not match Tamm41). Without one, a regex heuristic is used.
    """
    for alt in _split_alternates(base):
        if universe is None:
            if len(alt) >= 3 and _GENE_TOKEN_RE.match(alt):
                return True
        else:
            exact, lower = universe
            if alt.lower() in lower:
                return True
            if len(alt) >= 3 and any(g.startswith(alt) for g in exact):
                return True
    return False


def _clean_token(tok: str) -> str:
    return tok.strip().rstrip('+,;:').strip()


def split_marker_parenthetical(label: str,
                               genes: Optional[Iterable[str]] = None) -> Tuple[str, List[str]]:
    """
    Separate gene-list parentheticals from an annotation label.

    Each parenthetical is split into clauses (';') and segments (','). A
    segment where at least half of the word tokens are gene-like is treated as
    a marker list: its genes are collected and it is removed from the label
    (any non-gene, non-filler tokens such as 'TAM' or 'MHC-II-low' are kept).
    Segments without a gene majority are kept verbatim, so descriptive
    parentheticals like '(G2/M phase)' or '(zero high markers)' survive.

    Parameters
    ----------
    label : str
        Annotation label, e.g. 'cDC1 (Xcr1+ Clec9a+ Flt3+)'.
    genes : iterable of str, optional
        Known gene symbols (the analysis panel and/or `adata.var_names`) used
        to recognise gene tokens. If None a regex heuristic is used instead.

    Returns
    -------
    (clean_label, markers)
        `markers` are the gene tokens found (trailing '+' removed, level
        modifiers such as '-high' kept), e.g. ['Xcr1', 'Clec9a', 'Flt3'].
    """
    universe = _gene_universe(genes)
    markers: List[str] = []

    def process(match: 're.Match') -> str:
        clauses_out = []
        for clause in match.group(1).split(';'):
            segs_out = []
            for seg in clause.split(','):
                tokens = seg.split()
                words = [t for t in tokens if any(ch.isalnum() for ch in t)]
                if not words:
                    continue
                is_gene = {t: _is_gene_token(_MODIFIER_RE.sub('', _clean_token(t)), universe) for t in words}
                n_genes = sum(is_gene.values())
                if n_genes == 0 or n_genes * 2 < len(words):
                    # Descriptive segment: keep verbatim (still record any gene mentions).
                    markers.extend(_clean_token(t) for t in words if is_gene[t])
                    segs_out.append(seg.strip())
                    continue
                markers.extend(_clean_token(t) for t in words if is_gene[t])
                residual = [t for t in words if not is_gene[t] and not t.islower()]
                if residual:
                    segs_out.append(' '.join(residual))
            if segs_out:
                clauses_out.append(', '.join(segs_out))
        return f' ({"; ".join(clauses_out)})' if clauses_out else ''

    clean = _PAREN_RE.sub(process, label).strip()
    # De-duplicate markers, keep order.
    return clean, list(dict.fromkeys(markers))


def _parse_run_log(path: Path) -> Dict[str, Any]:
    """Best-effort recovery of run options/prompt from an annotate_*.log (pre-run_info.json runs)."""
    import ast
    text = path.read_text(encoding='utf-8', errors='replace')
    info: Dict[str, Any] = {'log_file': str(path)}
    m = re.search(r' Command: (.*)', text)
    if m:
        info['command'] = m.group(1).strip()
    m = re.search(r' options: (.*)', text)
    if m:
        for k, v in re.findall(r'(\w+)=(\S+)', m.group(1)):
            info[k] = None if v == 'None' else v
    m = re.search(r' tissue_type=(.*)', text)
    if m:
        try:
            info['tissue_type'] = ast.literal_eval(m.group(1).strip())
        except (ValueError, SyntaxError):
            info['tissue_type'] = m.group(1).strip()
    m = re.search(r'Prompt sent to model:\n(.*?)(?=^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} )',
                  text, re.S | re.M)
    if m:
        info['prompt'] = m.group(1).rstrip()
    m = re.search(r'Run started (\S+)', text)
    if m:
        info['timestamp'] = m.group(1)
    return info


# ---------------------------------------------------------------------------
# AnnoState: annotations + gene-level literature evidence
# ---------------------------------------------------------------------------
class AnnoState:
    """
    Cluster annotations together with the gene-level evidence behind them.

    The organising idea is that annotations are justified by genes, and genes
    are justified by literature: a `LitSource` (a URL, or an evidence tag such
    as 'canonical marker') is shared by any number of `GeneLit` items (one or
    more genes supported by that source). Evidence is recorded per cluster
    (`cluster_evidence`), and every `Annotation` (a label at one granularity)
    also keeps the union of the evidence of the clusters that carry it, so a
    shared coarse label such as 'Immune cell' lists all genes that supported
    it anywhere. Each cluster is assigned one `Annotation` per granularity
    level in `ctgrans`.

    Typical use is `AnnoState.from_annot(outdir)` on the directory written by
    ``survey annotate``, followed by `.apply(adata)` which writes the labels to
    `adata.obs` and a self-contained provenance record (model, prompt, run
    options, research summary, evidence tables) to `adata.uns['annostate']`.

    Parameters
    ----------
    adata : AnnData, optional
        Data to annotate. Clusters are taken from `adata.obs[col]`.
    col : str
        Categorical cluster column in `adata.obs`.
    ctgrans : list of str, optional
        Granularity level names, coarse to fine. Default ['ct1', 'ct2', 'ct3'].
    clusters : list of str, optional
        Cluster labels when `adata` is not given.
    info : dict, optional
        Free-form provenance (model, prompt, ...) stored alongside the annotations.
    """

    DEFAULT_CTGRANS = ('ct1', 'ct2', 'ct3')
    UNS_KEY = 'annostate'

    class LitSource:
        """A literature source (URL) or evidence tag (e.g. 'canonical marker')."""

        def __init__(self, ref: str, title: Optional[str] = None, excerpt: Optional[str] = None):
            if not isinstance(ref, str) or not ref.strip():
                raise ValueError('ref must be a non-empty string (URL or evidence tag)')
            for k, v in (('title', title), ('excerpt', excerpt)):
                if v is not None and not isinstance(v, str):
                    raise ValueError(f'{k} must be a string if provided')
            self.ref = ref.strip()
            self.title = title
            self.excerpt = excerpt

        @staticmethod
        def is_url(s: str) -> bool:
            return bool(re.match(r'https?://|www\.', s, re.IGNORECASE))

        @property
        def url(self) -> bool:
            return self.is_url(self.ref)

        @property
        def name(self) -> str:
            if self.title:
                return self.title
            if self.url:
                return re.sub(r'^(https?://)?(www\.)?', '', self.ref)
            return self.ref

        def to_dict(self) -> Dict[str, Any]:
            return {'ref': self.ref, 'title': self.title, 'excerpt': self.excerpt}

        @classmethod
        def from_dict(cls, d: Dict[str, Any]) -> 'AnnoState.LitSource':
            return cls(d['ref'], d.get('title'), d.get('excerpt'))

        def __repr__(self):
            return f'LitSource({self.ref!r}, title={self.title!r})'

        def __str__(self):
            return self.ref if not self.title else f'{self.title} <{self.ref}>'

    class GeneLit:
        """One or more genes whose relevance is supported by a single `LitSource`."""

        def __init__(self, genes: Union[str, Sequence[str]], source: 'AnnoState.LitSource',
                     name: Optional[str] = None):
            if isinstance(genes, str):
                genes = [genes]
            genes = list(genes)
            if not genes or not all(isinstance(g, str) for g in genes):
                raise ValueError('genes must be a gene name or a non-empty list of gene names')
            if not isinstance(source, AnnoState.LitSource):
                raise ValueError('source must be an AnnoState.LitSource')
            self.genes = genes
            self.source = source
            self.name = name if name is not None else ', '.join(genes)

        @property
        def key(self) -> Tuple[str, Tuple[str, ...]]:
            return self.source.ref, tuple(self.genes)

        def to_dict(self) -> Dict[str, Any]:
            return {'genes': list(self.genes), 'source': self.source.ref, 'name': self.name}

        def __repr__(self):
            return f'GeneLit({self.name!r}, source={self.source.ref!r})'

        def __str__(self):
            return f'{self.name} [{self.source}]'

    class Annotation:
        """A label at one granularity level plus its supporting evidence."""

        def __init__(self, ct: str,
                     genelist: Optional[Sequence[Union['AnnoState.GeneLit', str]]] = None,
                     desc: Optional[str] = None,
                     markers: Optional[Sequence[str]] = None,
                     raw: Optional[str] = None):
            if not isinstance(ct, str) or not ct.strip():
                raise ValueError('ct must be a non-empty string')
            if desc is not None and not isinstance(desc, str):
                raise ValueError('desc must be a string if provided')
            self.ct = ct.strip()
            self.desc = desc
            self.raw = raw if raw not in (None, self.ct) else None
            self.genelist: List[Union[AnnoState.GeneLit, str]] = []
            self.markers: List[str] = []
            for item in genelist or []:
                self.add_evidence(item)
            self.add_markers(markers or [])

        def add_evidence(self, item: Union['AnnoState.GeneLit', str]) -> None:
            """Append a `GeneLit` or bare gene name, ignoring exact duplicates."""
            if isinstance(item, AnnoState.GeneLit):
                if any(isinstance(g, AnnoState.GeneLit) and g.key == item.key for g in self.genelist):
                    return
            elif isinstance(item, str):
                if item in self.genelist:
                    return
            else:
                raise ValueError('evidence must be a GeneLit or a gene name string')
            self.genelist.append(item)

        def add_markers(self, markers: Iterable[str]) -> None:
            for m in markers:
                if m not in self.markers:
                    self.markers.append(m)

        def get_gene_names(self) -> List[str]:
            names: List[str] = []
            for item in self.genelist:
                names.extend(item.genes if isinstance(item, AnnoState.GeneLit) else [item])
            return list(dict.fromkeys(names))

        def copy(self) -> 'AnnoState.Annotation':
            return AnnoState.Annotation(self.ct, list(self.genelist), self.desc, list(self.markers), self.raw)

        def to_dict(self) -> Dict[str, Any]:
            return {
                'ct': self.ct,
                'raw': self.raw,
                'desc': self.desc,
                'markers': list(self.markers),
                'evidence': [g.to_dict() if isinstance(g, AnnoState.GeneLit) else {'genes': [g], 'source': None, 'name': g}
                             for g in self.genelist],
            }

        def __repr__(self):
            return f'Annotation({self.ct!r}, n_evidence={len(self.genelist)}, markers={self.markers})'

        def __str__(self):
            return self.ct

    # ------------------------------------------------------------------
    def __init__(self, adata=None, col: str = 'leiden', ctgrans: Optional[Sequence[str]] = None,
                 clusters: Optional[Sequence[str]] = None, info: Optional[Dict[str, Any]] = None):
        ctgrans = list(ctgrans) if ctgrans is not None else list(self.DEFAULT_CTGRANS)
        if not ctgrans or not all(isinstance(c, str) for c in ctgrans):
            raise ValueError('ctgrans must be a non-empty list of strings')
        if adata is not None:
            if not hasattr(adata, 'obs'):
                raise ValueError('adata must be an AnnData object')
            if col not in adata.obs.columns:
                raise ValueError(f'{col!r} is not a column in adata.obs')
            if not isinstance(adata.obs[col].dtype, pd.CategoricalDtype):
                raise ValueError(f'adata.obs[{col!r}] must be categorical')
            adata_clusters = [str(c) for c in adata.obs[col].cat.categories]
            if clusters is None:
                clusters = adata_clusters
            else:
                unknown = sorted(set(map(str, clusters)) - set(adata_clusters))
                if unknown:
                    raise ValueError(f'Clusters not found in adata.obs[{col!r}]: {unknown}')
        elif clusters is None:
            raise ValueError('Either adata or clusters must be provided')

        self.adata = adata
        self.col = col
        self.ctgrans = ctgrans
        self.clusters: List[str] = [str(c) for c in clusters]
        self.info: Dict[str, Any] = dict(info or {})
        self.sources: Dict[str, AnnoState.LitSource] = {}
        self.annotations: Dict[str, AnnoState.Annotation] = {}
        self.annots: Dict[str, Dict[str, Optional[AnnoState.Annotation]]] = {
            c: {g: None for g in ctgrans} for c in self.clusters}
        self.cluster_evidence: Dict[str, List[Union[AnnoState.GeneLit, str]]] = {c: [] for c in self.clusters}
        self._check_genes = True

    def __str__(self):
        n_done = sum(a is not None for d in self.annots.values() for a in d.values())
        n_slots = len(self.clusters) * len(self.ctgrans)
        lines = [f'AnnoState: {len(self.clusters)} clusters (column {self.col!r}) x {len(self.ctgrans)} levels '
                 f'{self.ctgrans}, {n_done}/{n_slots} assigned',
                 f'  {len(self.annotations)} annotations, {len(self.sources)} sources '
                 f'({sum(s.url for s in self.sources.values())} URLs)']
        if self.info.get('model'):
            lines.append(f'  model={self.info.get("model")} thinking_level={self.info.get("thinking_level")} '
                         f'run={self.info.get("timestamp")}')
        return '\n'.join(lines)

    __repr__ = __str__

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def get_source(self, ref: str, title: Optional[str] = None,
                   excerpt: Optional[str] = None) -> 'AnnoState.LitSource':
        """Return the shared `LitSource` for `ref`, creating it on first use."""
        ref = ref.strip()
        src = self.sources.get(ref)
        if src is None:
            src = self.sources[ref] = AnnoState.LitSource(ref, title, excerpt)
        else:
            src.title = src.title or title
            src.excerpt = src.excerpt or excerpt
        return src

    def add_annotation(self, ct: str,
                       genelist: Optional[Sequence[Union['AnnoState.GeneLit', str]]] = None,
                       desc: Optional[str] = None,
                       markers: Optional[Sequence[str]] = None,
                       raw: Optional[str] = None,
                       exist_ok: bool = False) -> 'AnnoState.Annotation':
        """
        Register an annotation label (shared across any clusters that carry it).

        If the label already exists and `exist_ok` is True, the new evidence,
        markers and description are merged into the existing entry.
        """
        annot = self.annotations.get(ct.strip())
        if annot is not None:
            if not exist_ok:
                raise ValueError(f'Annotation {ct!r} already exists; pass exist_ok=True to merge')
            for item in genelist or []:
                annot.add_evidence(item)
            annot.add_markers(markers or [])
            annot.desc = annot.desc or desc
            return annot
        annot = AnnoState.Annotation(ct, genelist, desc, markers, raw)
        for src in (g.source for g in annot.genelist if isinstance(g, AnnoState.GeneLit)):
            self.sources.setdefault(src.ref, src)
        if self.adata is not None and self._check_genes:
            missing = [g for g in annot.get_gene_names() if g not in self.adata.var_names]
            if missing:
                warnings.warn(f'Annotation {ct!r}: genes not in adata.var_names: {missing}')
        self.annotations[annot.ct] = annot
        return annot

    def add_evidence(self, clust: str, item: Union['AnnoState.GeneLit', str]) -> None:
        """Record a `GeneLit` (or bare gene name) as evidence for cluster `clust`."""
        clust = str(clust)
        if clust not in self.cluster_evidence:
            raise ValueError(f'{clust!r} is not a known cluster')
        existing = self.cluster_evidence[clust]
        if isinstance(item, AnnoState.GeneLit):
            self.sources.setdefault(item.source.ref, item.source)
            if any(isinstance(g, AnnoState.GeneLit) and g.key == item.key for g in existing):
                return
        elif item in existing:
            return
        existing.append(item)

    def annotate(self, clust: str, ctgran: str, ct: Optional[str] = None,
                 genelist: Optional[Sequence[Union['AnnoState.GeneLit', str]]] = None,
                 desc: Optional[str] = None, markers: Optional[Sequence[str]] = None,
                 raw: Optional[str] = None, overwrite: bool = False) -> 'AnnoState.Annotation':
        """
        Assign label `ct` to cluster `clust` at level `ctgran`.

        `genelist` is recorded as evidence for the cluster and merged into the
        (shared) annotation, which is registered via `add_annotation` on first use.
        """
        clust = str(clust)
        if clust not in self.annots:
            raise ValueError(f'{clust!r} is not a known cluster')
        if ctgran not in self.ctgrans:
            raise ValueError(f'{ctgran!r} is not one of the levels {self.ctgrans}')
        if self.annots[clust][ctgran] is not None and not overwrite:
            raise ValueError(f'Cluster {clust} already annotated at level {ctgran!r}; set overwrite=True')
        if ct is None:
            raise ValueError('ct must be provided')
        annot = self.add_annotation(ct, genelist, desc, markers, raw, exist_ok=True)
        for item in genelist or []:
            self.add_evidence(clust, item)
        self.annots[clust][ctgran] = annot
        return annot

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------
    def evidence(self, clust: str) -> List['AnnoState.GeneLit']:
        """`GeneLit` evidence recorded for cluster `clust`."""
        return [g for g in self.cluster_evidence[str(clust)] if isinstance(g, AnnoState.GeneLit)]

    def markers(self, clust: str) -> List[str]:
        """Marker genes recorded on any level of cluster `clust` (from label parentheticals)."""
        out: List[str] = []
        for annot in self.annots[str(clust)].values():
            if annot is not None:
                out.extend(m for m in annot.markers if m not in out)
        return out

    def table(self) -> pd.DataFrame:
        """Clusters x levels label table, plus a 'markers' column."""
        rows = {}
        for clust, levels in self.annots.items():
            row = {g: (a.ct if a is not None else None) for g, a in levels.items()}
            row['markers'] = ', '.join(self.markers(clust))
            rows[clust] = row
        df = pd.DataFrame.from_dict(rows, orient='index')
        df.index.name = self.col
        return df

    def evidence_table(self) -> pd.DataFrame:
        """Long table: one row per (cluster, gene, source)."""
        rows = []
        for clust in self.clusters:
            for gl in self.evidence(clust):
                for gene in gl.genes:
                    rows.append({'cluster': clust, 'gene': gene, 'source': gl.source.ref,
                                 'is_url': gl.source.url, 'title': gl.source.title or ''})
        return pd.DataFrame(rows, columns=['cluster', 'gene', 'source', 'is_url', 'title'])

    def check_markers(self) -> pd.DataFrame:
        """
        Soft check: is each gene mentioned in a label parenthetical also cited?

        Returns a table with columns cluster, marker (as written), gene (each
        expanded symbol), cited (bool).
        """
        rows = []
        for clust in self.clusters:
            cited = {g.lower() for gl in self.evidence(clust) for g in gl.genes}
            for marker in self.markers(clust):
                for gene in _split_alternates(_MODIFIER_RE.sub('', marker)):
                    rows.append({'cluster': clust, 'marker': marker, 'gene': gene,
                                 'cited': gene.lower() in cited})
        return pd.DataFrame(rows, columns=['cluster', 'marker', 'gene', 'cited'])

    def missing(self) -> List[Tuple[str, str]]:
        return [(c, g) for c, d in self.annots.items() for g, a in d.items() if a is None]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-serialisable snapshot; inverse of `from_dict`."""
        def ev(item):
            return item.to_dict() if isinstance(item, AnnoState.GeneLit) else {'genes': [item], 'source': None, 'name': item}
        return {
            'col': self.col,
            'ctgrans': list(self.ctgrans),
            'clusters': list(self.clusters),
            'info': self.info,
            'sources': [s.to_dict() for s in self.sources.values()],
            'annotations': [a.to_dict() for a in self.annotations.values()],
            'annots': {c: {g: (a.ct if a is not None else None) for g, a in d.items()}
                       for c, d in self.annots.items()},
            'cluster_evidence': {c: [ev(i) for i in items] for c, items in self.cluster_evidence.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], adata=None) -> 'AnnoState':
        state = cls(adata=adata, col=d['col'], ctgrans=d['ctgrans'], clusters=d['clusters'], info=d.get('info'))
        state._check_genes = False  # restoring a recorded state; gene membership was checked at build time
        for s in d.get('sources', []):
            state.sources[s['ref']] = cls.LitSource.from_dict(s)

        def ev(e):
            return (cls.GeneLit(e['genes'], state.get_source(e['source']), e.get('name'))
                    if e.get('source') else e['genes'][0])
        for a in d.get('annotations', []):
            state.add_annotation(a['ct'], [ev(e) for e in a.get('evidence', [])],
                                 a.get('desc'), a.get('markers'), a.get('raw'))
        for clust, levels in d.get('annots', {}).items():
            for ctgran, ct in levels.items():
                if ct is not None:
                    state.annots[clust][ctgran] = state.annotations[ct]
        for clust, items in d.get('cluster_evidence', {}).items():
            for e in items:
                state.add_evidence(clust, ev(e))
        state._check_genes = True
        return state

    def to_json(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding='utf-8')
        return path

    @classmethod
    def from_json(cls, path: Union[str, Path], adata=None) -> 'AnnoState':
        return cls.from_dict(json.loads(Path(path).read_text(encoding='utf-8')), adata=adata)

    @classmethod
    def from_adata(cls, adata, key: str = UNS_KEY) -> 'AnnoState':
        """Rebuild the state stored by `apply` in `adata.uns[key]`."""
        return cls.from_dict(json.loads(adata.uns[key]['state']), adata=adata)

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    def apply(self, adata=None, key: str = UNS_KEY, overwrite: bool = False) -> None:
        """
        Write labels to `adata.obs[ctgran]` for each level and store provenance.

        `adata.uns[key]` receives: 'info' (run metadata as strings), 'annots'
        (the `table()` DataFrame), 'evidence' (the `evidence_table()`
        DataFrame) and 'state' (JSON of `to_dict()`, see `from_adata`).
        """
        adata = adata if adata is not None else self.adata
        if adata is None:
            raise ValueError('No adata to apply to')
        missing = self.missing()
        if missing:
            raise ValueError(f'Unassigned (cluster, level) slots: {missing}')
        if self.col not in adata.obs.columns:
            raise ValueError(f'{self.col!r} is not a column in adata.obs')
        present = set(adata.obs[self.col].astype(str).unique())
        unknown = sorted(present - set(self.clusters))
        if unknown:
            raise ValueError(f'adata.obs[{self.col!r}] has clusters with no annotation: {unknown}')
        clashes = [g for g in self.ctgrans if g in adata.obs.columns]
        if clashes and not overwrite:
            raise ValueError(f'adata.obs already has columns {clashes}; set overwrite=True')

        for ctgran in self.ctgrans:
            mapper = {c: d[ctgran].ct for c, d in self.annots.items()}
            adata.obs[ctgran] = adata.obs[self.col].astype(str).map(mapper).astype('category')

        info = {k: ('' if v is None else v if isinstance(v, str) else json.dumps(v, default=str))
                for k, v in self.info.items()}
        adata.uns[key] = {
            'info': info,
            'annots': self.table(),
            'evidence': self.evidence_table(),
            'state': json.dumps(self.to_dict(), default=str),
        }

    # ------------------------------------------------------------------
    # Construction from `survey annotate` outputs
    # ------------------------------------------------------------------
    @classmethod
    def from_annot(cls, outdir: Union[str, Path], adata=None, col: str = 'leiden',
                   ctgrans: Optional[Sequence[str]] = None,
                   artifact_dir: Optional[Union[str, Path]] = None,
                   genes: Optional[Iterable[str]] = None,
                   strip_markers: bool = True, verbose: bool = True) -> 'AnnoState':
        """
        Build an `AnnoState` from the directory written by ``survey annotate``.

        Reads ``annots.csv`` / ``citations.csv`` (and ``response.json`` for the
        research summary), plus ``run_info.json`` - or, for older runs, the
        newest ``annotate_*.log`` - for provenance (model, options, prompt).
        Citations are grouped per cluster and source into `GeneLit` evidence
        recorded for that cluster (and merged into its label at every level, so
        shared coarse/medium labels accumulate the evidence of all their clusters).

        Parameters
        ----------
        outdir : path
            Output directory of the run.
        adata : AnnData, optional
            If given, clusters are validated against `adata.obs[col]` and its
            `var_names` extend the gene universe used to recognise markers.
        col, ctgrans
            See class docstring. `ctgrans` must have 3 entries, mapped to the
            coarse/medium/fine annotations in order.
        artifact_dir : path, optional
            Where to find ``mean_expr_levels.csv`` / ``gene_list.txt`` for the
            gene universe; defaults to `outdir`.
        genes : iterable of str, optional
            Explicit gene universe (overrides file lookup).
        strip_markers : bool
            Remove gene-list parentheticals from labels (they are recorded as
            `Annotation.markers` and the original label as `Annotation.raw`).
        verbose : bool
            Print a summary, including label markers that have no citation.
        """
        outdir = Path(outdir)
        artifact_dir = Path(artifact_dir) if artifact_dir is not None else outdir
        ctgrans = list(ctgrans) if ctgrans is not None else list(cls.DEFAULT_CTGRANS)
        if len(ctgrans) != 3:
            raise ValueError('ctgrans must have exactly 3 entries (coarse, medium, fine)')

        annots_df = pd.read_csv(outdir / ANNOTS_FILE, dtype=str, keep_default_na=False)
        cites_df = pd.read_csv(outdir / CITATIONS_FILE, dtype=str, keep_default_na=False)

        # --- provenance ---
        info: Dict[str, Any] = {}
        if (outdir / RUN_INFO_FILE).exists():
            info.update(json.loads((outdir / RUN_INFO_FILE).read_text(encoding='utf-8')))
        else:
            logs = sorted(outdir.glob(LOG_GLOB))
            if logs:
                info.update(_parse_run_log(logs[-1]))
        if (outdir / RESPONSE_FILE).exists():
            resp = json.loads((outdir / RESPONSE_FILE).read_text(encoding='utf-8'))
            info['research_summary'] = resp.get('research_summary')
        info.setdefault('outdir', str(outdir.resolve()))
        info['annots_file'] = ANNOTS_FILE
        info['citations_file'] = CITATIONS_FILE

        # --- gene universe for marker detection ---
        universe: Set[str] = set(cites_df['gene'])
        if genes is not None:
            universe.update(map(str, genes))
        else:
            if (artifact_dir / ARTIFACT_FILES[0]).exists():
                with open(artifact_dir / ARTIFACT_FILES[0], newline='') as f:
                    universe.update(next(csv.reader(f))[1:])
            elif (artifact_dir / 'gene_list.txt').exists():
                universe.update(l.strip() for l in (artifact_dir / 'gene_list.txt').read_text().splitlines() if l.strip())
            elif adata is None:
                warnings.warn('No gene panel found (mean_expr_levels.csv / gene_list.txt) and no adata; '
                              'marker detection falls back to citation genes + a regex heuristic.')
        if adata is not None:
            universe.update(map(str, adata.var_names))

        clusters = list(annots_df['cluster_id'])
        if adata is not None:
            obs_col = adata.obs[col]
            if hasattr(obs_col, 'cat'):
                categories = obs_col.cat.categories
            else:
                # warnings.warn(
                #     f"adata.obs[{col!r}] is not categorical; using unique non-null values as cluster labels"
                # )
                categories = obs_col.dropna().unique()
            adata_clusters = {str(c) for c in categories}
            unannotated = sorted(adata_clusters - set(clusters))
            if unannotated:
                warnings.warn(f'Clusters in adata.obs[{col!r}] without annotations: {unannotated}')
        state = cls(adata=adata, col=col, ctgrans=ctgrans, clusters=clusters, info=info)
        state._check_genes = False  # one consolidated check below instead of per shared label

        # --- evidence per cluster: group citations by source ---
        evidence: Dict[str, List[AnnoState.GeneLit]] = {}
        for clust, grp in cites_df.groupby('cluster_id', sort=False):
            by_src: Dict[str, List[str]] = {}
            for gene, ref in zip(grp['gene'], grp['citation_url']):
                ref = ref.strip() or 'unspecified'
                if gene not in by_src.setdefault(ref, []):
                    by_src[ref].append(gene)
            evidence[clust] = [cls.GeneLit(gs, state.get_source(ref)) for ref, gs in by_src.items()]

        # --- annotations ---
        for row in annots_df.itertuples(index=False):
            clust = row.cluster_id
            labels = [row.coarse_annotation, row.medium_annotation, row.fine_annotation]
            genelist = evidence.get(clust, [])
            if not genelist:
                warnings.warn(f'Cluster {clust}: no citations returned')
            for ctgran, raw in zip(ctgrans, labels):
                clean, markers = split_marker_parenthetical(raw, universe)
                label = clean if strip_markers else raw
                state.annotate(clust, ctgran, ct=label, genelist=genelist, markers=markers, raw=raw)
        state._check_genes = True
        if adata is not None:
            cited = {g for gls in evidence.values() for gl in gls for g in gl.genes}
            missing = sorted(cited - set(map(str, adata.var_names)))
            if missing:
                warnings.warn(f'Cited genes not in adata.var_names: {missing}')

        if verbose:
            print(state)
            chk = state.check_markers()
            if not chk.empty:
                n_uncited = int((~chk['cited']).sum())
                print(f'  label markers: {len(chk)} gene mentions, {n_uncited} without a citation')
                for clust, grp in chk[~chk['cited']].groupby('cluster', sort=False):
                    print(f'    cluster {clust}: uncited {", ".join(grp["gene"])}')
        return state


# ---------------------------------------------------------------------------
# Human Protein Atlas lookup (moved from celltype.py)
# ---------------------------------------------------------------------------
def get_hpa_single_cell_data(
    genes: Union[str, List[str]],
    tissues: Union[str, List[str]] = 'liver',
    verbosity: int = 0
) -> Union[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """
    Query the Human Protein Atlas for single-cell expression data.
    
    Retrieves single-cell gene expression data from the Human Protein Atlas
    for specified genes and tissues. Returns data as a DataFrame with genes
    as rows and cell types as columns organized by legend and label.
    
    Parameters
    ----------
    genes : str or list of str
        Gene symbol(s) to query. Can be mouse or human genes (automatically
        converted to uppercase for querying).
    tissues : str or list of str, optional
        Tissue(s) to query. If a list is provided, returns a dictionary of
        DataFrames, one per tissue. Default is 'liver'.
    verbosity : int, optional
        Controls output verbosity. 0 = silent except errors, 1 = print status
        messages. Default is 0.
    
    Returns
    -------
    pd.DataFrame or dict of pd.DataFrame
        If `tissues` is a string: Returns a DataFrame with genes as rows and
        a MultiIndex column structure (legend, label) containing expression
        values.
        If `tissues` is a list: Returns a dictionary where keys are tissue
        names and values are DataFrames as described above.
    
    Examples
    --------
    >>> # Query single gene and tissue
    >>> df = get_hpa_single_cell_data('TP53', tissue='liver')
    
    >>> # Query multiple genes
    >>> df = get_hpa_single_cell_data(['TP53', 'BRCA1'], tissue='liver')
    
    >>> # Query multiple tissues
    >>> results = get_hpa_single_cell_data(['TP53', 'BRCA1'], 
    ...                                      tissues=['liver', 'kidney'])
    >>> liver_df = results['liver']
    
    Notes
    -----
    Gene symbols are automatically converted to uppercase to handle both
    mouse and human gene nomenclature. The function uses the HPA API to
    resolve gene symbols to Ensembl IDs before scraping tissue-specific
    single-cell data.
    """
    import requests
    from bs4 import BeautifulSoup

    # Normalize inputs
    if isinstance(genes, str):
        genes = [genes]
    genes = [gene.upper() for gene in genes]
    
    if isinstance(tissues, str):
        tissues = [tissues]
        return_dict = False
    else:
        return_dict = True
    
    api_url = "https://www.proteinatlas.org/api/search_download.php"
    results = {}
    
    # Process each tissue
    for tissue in tissues:
        tissue_data = {}
        
        for gene in genes:
            if verbosity >= 1:
                print(f"Processing {gene} for {tissue}...")
            
            # Step 1: Query API for Ensembl ID
            params = {
                'search': gene,
                'format': 'json',
                'columns': 'g,eg',
                'compress': 'no'
            }
            
            try:
                api_resp = requests.get(api_url, params=params)
                
                if api_resp.status_code == 400:
                    if verbosity >= 1:
                        print(f"Bad request for {gene}. Skipping.")
                    continue
                elif api_resp.status_code == 500:
                    if verbosity >= 1:
                        print(f"Server error for {gene}. Skipping.")
                    continue
                
                api_resp.raise_for_status()
                data = api_resp.json()
                
                if not data:
                    if verbosity >= 1:
                        print(f"No match found in HPA for gene: {gene}")
                    continue
                
                top_match = data[0]
                gene_symbol = top_match.get('Gene', top_match.get('g'))
                ensembl_id = top_match.get('Ensembl', top_match.get('eg'))
                
                if not gene_symbol or not ensembl_id:
                    if verbosity >= 1:
                        print(f"Could not extract IDs for {gene}")
                    continue
                
                # Step 2: Fetch and parse HTML
                target_url = f"https://www.proteinatlas.org/{ensembl_id}-{gene_symbol}/single+cell/{tissue}"
                html_resp = requests.get(target_url)
                html_resp.raise_for_status()
                
                soup = BeautifulSoup(html_resp.text, 'html.parser')
                
                # Step 3: Extract barChart data
                target_script = None
                for script in soup.find_all('script'):
                    if script.string and "$('#sc_detail_summary').barChart([" in script.string:
                        target_script = script.string
                        break
                
                if not target_script:
                    if verbosity >= 1:
                        print(f"Could not find barChart data for {gene} in {tissue}")
                    continue
                
                match = re.search(r"\$\('#sc_detail_summary'\)\.barChart\((\[.*?\])[,)]", target_script)
                
                if not match:
                    if verbosity >= 1:
                        print(f"Could not parse barChart data for {gene} in {tissue}")
                    continue
                
                json_string = match.group(1)
                data_list = json.loads(json_string)
                
                # Step 4: Process data for this gene
                gene_data = {}
                for item in data_list:
                    legend = item.get('legend', '')
                    label = item.get('label', '')
                    value = item.get('value', 0)
                    gene_data[(legend, label)] = value
                
                tissue_data[gene_symbol] = gene_data
                
                if verbosity >= 1:
                    print(f"Successfully processed {gene_symbol} ({ensembl_id}) for {tissue}")
                
            except requests.exceptions.RequestException as e:
                if verbosity >= 1:
                    print(f"Network error for {gene}: {e}")
                continue
            except json.JSONDecodeError as e:
                if verbosity >= 1:
                    print(f"JSON parsing error for {gene}: {e}")
                continue
        
        # Convert tissue data to DataFrame
        if tissue_data:
            df = pd.DataFrame.from_dict(tissue_data, orient='index')
            df.columns = pd.MultiIndex.from_tuples(df.columns, names=['legend', 'label'])
            df.index.name = 'gene'
            results[tissue] = df
        else:
            if verbosity >= 1:
                print(f"No data retrieved for {tissue}")
            results[tissue] = pd.DataFrame()
    
    # Return format based on input
    if return_dict:
        return results
    else:
        return results[tissues[0]]


# ---------------------------------------------------------------------------
# Legacy manual annotation-transfer class (moved from celltype.py).
# Superseded by the Gemini workflow + AnnoState.from_annot; kept for reference.
# ---------------------------------------------------------------------------
# class Annotate:
#     """Manages annotation transfer from a reference dataframe to an AnnData object.
#
#     This class provides a semi-automated workflow to map cell type annotations
#     from a reference `pandas.DataFrame` onto the clusters of a `scanpy.AnnData`
#     object. It assumes the reference annotations follow a hierarchical structure
#     (e.g., Level 1: Immune, Level 2: T-cell, Level 3: CD4+ T-cell).
#
#     The workflow involves three main steps:
#     1.  **Initialization**: The object is created, which automatically builds the
#         annotation hierarchy, aligns the reference and target datasets by a
#         shared identifier, and calculates the mapping rates between each cluster
#         and the available annotations.
#     2.  **Inspection**: Helper methods like `show_tree()` and `print_low_map_rates()`
#         are used to understand the annotation structure and identify clusters
#         that cannot be automatically annotated with high confidence.
#     3.  **Application**: The `apply()` method is called with a confidence
#         threshold and a manual mapping for low-confidence clusters. This adds
#         the new, complete annotation columns to `adata.obs`.
#
#     Parameters
#     ----------
#     adata : sc.AnnData
#         The annotated data matrix to which annotations will be added.
#     df : pd.DataFrame
#         A dataframe containing the reference annotations. It must contain the
#         `id_var` column and the columns specified in `annot_vars`.
#     annot_vars : List[str]
#         A list of column names in `df` that represent the annotation
#         hierarchy, ordered from the most general to the most granular.
#     id_var : str, optional
#         The name of the column present in both `adata.obs` and `df` used to
#         align cells between the two datasets. Defaults to the reaction id "rxn".
#     cluster_key : str, optional
#         The column name in `adata.obs` that contains the cluster labels
#         (e.g., 'leiden', 'louvain'). Defaults to 'leiden'.
#
#     Attributes
#     ----------
#     adata : sc.AnnData
#         The `AnnData` object being annotated.
#     annot_vars : List[str]
#         The list of hierarchical annotation column names.
#     hierarchy_root : anytree.Node
#         The root node of the annotation hierarchy tree built from `df`.
#     leaf_id_map : Dict[str, int]
#         A dictionary mapping the most granular annotation labels (leaves) to
#         unique integer IDs.
#     mapping : Dict[str, ClusterMap]
#         A dictionary where keys are cluster labels and values are `ClusterMap`
#         objects containing mapping statistics for that cluster.
#
#     Examples
#     --------
#     >>> # Assume `adata` is a clustered AnnData object and `ref_df` is a DataFrame
#     >>> # with annotations.
#     >>> # ref_df might look like:
#     >>> #           rxn   ct1          ct2
#     >>> # ACGT-1-0  r1    Immune       T-cell
#     >>> # TGCA-1-0  r2    Immune       B-cell
#     >>>
#     >>> # 1. Initialize the Annotate object
#     >>> annotator = Annotate(
#     ...     adata=adata,
#     ...     df=ref_df,
#     ...     annot_vars=['ct1', 'ct2'],
#     ...     id_var='rxn',
#     ...     cluster_key='leiden'
#     ... )
#
#     >>> # 2. Inspect the hierarchy and mapping rates
#     >>> annotator.show_tree()
#     --- Detected Annotation Hierarchy ---
#     ROOT
#     └── Immune
#         ├── T-cell (ID: 0)
#         └── B-cell (ID: 1)
#     -----------------------------------
#
#     >>> # Identify clusters that need manual annotation (e.g., max proportion < 75%)
#     >>> annotator.print_low_map_rates(map_thresh=0.75)
#     Cluster 5:
#     T-cell (0): 0.60, B-cell (1): 0.35
#
#     >>> # 3. Apply the annotations
#     >>> # For cluster '5', we decide to call it 'T-cell' using its leaf ID.
#     >>> # For cluster '8', we define a completely new annotation path.
#     >>> cluster_assignments = {
#     ...     '5': 0,  # Assign using leaf ID for T-cell
#     ...     '8': ['Stromal', 'Fibroblast']
#     ... }
#     >>> annotator.apply(threshold=0.75, cluster_map=cluster_assignments)
#
#     >>> # 4. Verify the results
#     >>> print(adata.obs[['leiden', 'ct1', 'ct2']].head())
#     """
#     class ClusterMap:
#         """A simple data class to hold mapping results for a single cluster."""
#         def __init__(self, cluster, prop_new, vcounts):
#             self.cluster = cluster
#             self.prop_new = prop_new
#             self.vcounts = vcounts
#
#         def __repr__(self):
#             return f"ClusterMap({self.cluster})"
#
#     def __init__(
#         self,
#         adata: sc.AnnData,
#         df: pd.DataFrame,
#         annot_vars: List[str],
#         id_var: str = "rxn",
#         cluster_key: str = 'leiden',
#         verbose=False
#     ):
#         # --- Input Validation ---
#         if not isinstance(adata, sc.AnnData):
#             raise TypeError("`adata` must be a `scanpy.AnnData` object.")
#         if not isinstance(df, pd.DataFrame):
#             raise TypeError("`df` must be a `pandas.DataFrame` object.")
#         if not is_listlike(annot_vars) or not all(isinstance(i, str) for i in annot_vars):
#             raise TypeError("`annot_vars` must be a list-like object of strings.")
#         if not isinstance(id_var, str):
#             raise TypeError("`id_var` must be a string.")
#         if not isinstance(cluster_key, str):
#             raise TypeError("`cluster_key` must be a string.")
#
#         # svc.meta.is_key_categorical(adata, cluster_key, error=True)
#         clusters = adata.obs[cluster_key].cat.categories
#
#         # --- Compatibility Checks ---
#         if id_var not in df.columns:
#             raise ValueError(f"The `id_var` '{id_var}' is not a column in the provided DataFrame `df`.")
#         if id_var not in adata.obs.columns:
#             raise ValueError(f"The `id_var` '{id_var}' is not a column in `adata.obs`.")
#
#         missing_annot_vars = [col for col in annot_vars if col not in df.columns]
#         if missing_annot_vars:
#             raise ValueError(f"The following `annot_vars` are not in the provided DataFrame `df`: {missing_annot_vars}")
#
#         if cluster_key not in adata.obs.columns:
#             raise ValueError(f"The `cluster_key` '{cluster_key}' is not a column in `adata.obs`.")
#
#         # --- Store attributes ---
#         self.adata = adata
#         self.obs = adata.obs.copy()
#         self.df = df.copy()
#         self.annot_vars = annot_vars
#         self.id_var = id_var
#         self.cluster_key = cluster_key
#         self.verbose = verbose
#
#         self.clusters = clusters
#         self.hierarchy_root = None
#         self.leaf_id_map = None
#         self.mapping = {}
#
#
#         # --- Build Hierarchy ---
#         self._build_hierarchy_tree()
#
#         # --- Align Cell Barcodes ---
#         self.align_cell_barcodes(self.adata, self.df, self.id_var, verbose=self.verbose)
#
#         # --- Create Cluster Mapping ---
#         self._add_mapping()
#
#         if self.verbose:
#             print("Annotate class initialized successfully.")
#
#     def _build_hierarchy_tree(self):
#         """Builds an anytree representation of the annotation hierarchy.
#
#         This internal method validates that the hierarchy defined by `annot_vars`
#         is a valid tree structure (i.e., each child has only one parent) and
#         then constructs the tree. It correctly handles cases where nodes at
#         different levels share the same name.
#         """
#         if self.verbose:
#             print("Detecting and validating hierarchy...")
#         hierarchy_df = self.df[self.annot_vars].drop_duplicates().dropna(how='all')
#
#         leaf_labels = self.df[self.annot_vars[-1]].dropna().unique()
#         self.leaf_id_map = {label: i for i, label in enumerate(leaf_labels)}
#
#         if len(self.annot_vars) < 2:
#             warnings.warn("Warning: Less than 2 `annot_vars` provided. No hierarchy to build.")
#             self.hierarchy_root = Node("ROOT")
#             if len(self.annot_vars) == 1:
#                 for label in hierarchy_df[self.annot_vars[0]].unique():
#                     Node(label, parent=self.hierarchy_root, uid=self.leaf_id_map.get(label))
#             return
#
#         for i in range(1, len(self.annot_vars)):
#             parent_col = self.annot_vars[i-1]
#             child_col = self.annot_vars[i]
#             inconsistency_check = hierarchy_df.dropna(subset=[child_col]).groupby(child_col, observed=True)[parent_col].nunique()
#             if inconsistency_check.max() > 1:
#                 offenders = inconsistency_check[inconsistency_check > 1].index.tolist()
#                 raise ValueError(
#                     f"Hierarchy is invalid. Labels in '{child_col}' map to multiple "
#                     f"labels in '{parent_col}'.\nOffending labels: {offenders[:5]}"
#                 )
#
#         self.hierarchy_root = Node("ROOT")
#         node_map = {(): self.hierarchy_root} 
#
#         for _, row in hierarchy_df.iterrows():
#             path_prefix = ()
#             for label in row:
#                 if pd.isna(label):
#                     break
#                 current_path = path_prefix + (label,)
#                 if current_path not in node_map:
#                     parent_node = node_map[path_prefix]
#                     node = Node(label, parent=parent_node)
#                     node_map[current_path] = node
#                 path_prefix = current_path
#
#         for leaf in self.hierarchy_root.leaves:
#             if leaf.name in self.leaf_id_map:
#                 leaf.uid = self.leaf_id_map[leaf.name]
#
#         if self.verbose:
#             print("Hierarchy tree built successfully.")
#
#     @staticmethod
#     def align_cell_barcodes(adata, df, id_var, verbose=False):
#         """Aligns cell barcodes between `adata.obs` and the reference `df`.
#
#         This internal method handles cases where cell barcodes may require a
#         batch identifier to be unique. It modifies `self.df` in place to ensure
#         its index aligns with `self.adata.obs.index`.
#         """
#         if verbose:
#             print("Aligning cell barcodes...")
#
#         adata.obs['detected_batch'] = adata.obs.index.str.split('-').str[1]
#
#         try:
#             id_to_batch_map = get_functional_dependency(adata.obs, (id_var, 'detected_batch'))
#         except ValueError as e:
#             raise ValueError(f"Could not create a unique mapping from '{id_var}' to 'detected_batch' in adata.obs. {e}")
#
#         df['correct_batch'] = df[id_var].map(id_to_batch_map)
#         df.dropna(inplace=True)
#
#         nucleotides = df.index.str.split('-').str[0]
#         new_index = nucleotides + '-' + df['correct_batch'].astype(str)
#
#         df.index = new_index
#         df.drop(columns=['correct_batch', id_var], inplace=True)
#
#         if verbose:
#             print("Cell barcodes aligned.")
#
#     def _add_mapping(self):
#         """Calculates annotation proportions for each cluster.
#
#         This internal method iterates through each cluster in `adata`, finds the
#         common cells with the reference `df`, and calculates the proportion of
#         each granular annotation within those common cells. Results are stored in
#         `self.mapping`.
#         """
#         if self.verbose:
#             print("Mapping clusters to annotations...")
#         self.mapping = {}
#         granular_annot_col = self.annot_vars[-1]
#
#         for cluster in self.clusters:
#             cluster_cells = self.obs.index[self.obs[self.cluster_key] == cluster]
#             common_cells = cluster_cells.intersection(self.df.index)
#
#             if len(cluster_cells) > 0:
#                 prop_new = 1 - (len(common_cells) / len(cluster_cells))
#             else:
#                 prop_new = 0.0
#
#             if not common_cells.empty:
#                 vcounts = self.df.loc[common_cells, granular_annot_col].value_counts(normalize=True)
#             else:
#                 vcounts = pd.Series(dtype=float)
#
#             vcounts = vcounts[vcounts > 0]
#             self.mapping[cluster] = self.ClusterMap(
#                 cluster=cluster,
#                 prop_new=prop_new,
#                 vcounts=vcounts
#             )
#         if self.verbose:
#             print("Cluster mapping complete.")
#
#     def get_max_map_rates(self) -> Dict[str, float]:
#         """Gets the maximum mapping rate for each cluster.
#
#         Returns
#         -------
#         Dict[str, float]
#             A dictionary where keys are cluster labels and values are the
#             highest proportion of any single annotation within that cluster.
#         """
#         max_map_rates = {}
#         for cluster in self.clusters:
#             cluster_map = self.mapping[cluster]
#             max_rate = cluster_map.vcounts.max() if not cluster_map.vcounts.empty else 0
#             max_map_rates[cluster] = max_rate
#         return max_map_rates
#
#     def get_high_prop_new_rates(self, thresh: float = 0.75) -> pd.Series:
#         """Gets cluster proportions for clusters whose prop_new is above a confidence threshold.
#
#         Parameters
#         ----------
#         thresh : float, optional
#             The confidence threshold. Any cluster whose prop_new is greater than this
#             value will be included. Defaults to 0.75.
#
#         Returns
#         -------
#         pd.Series
#             A multi-indexed Series showing the annotation proportions for all
#             high-confidence clusters.
#         """
#
#         high_prop_new_rates = {i: self.mapping[i].prop_new for i in self.clusters if self.mapping[i].prop_new >= thresh}
#
#         return pd.Series(high_prop_new_rates)
#
#     def get_low_map_rates(self, thresh: float = 0.75) -> pd.Series:
#         """Gets annotation proportions for clusters below a confidence threshold.
#
#         Parameters
#         ----------
#         thresh : float, optional
#             The confidence threshold. Any cluster whose top-matching annotation
#             has a proportion less than this value will be included.
#             Defaults to 0.75.
#
#         Returns
#         -------
#         pd.Series
#             A multi-indexed Series showing the annotation proportions for all
#             low-confidence clusters.
#         """
#         low_map_rates = []
#         low_map_rate_clusters = []
#         for cluster in self.clusters:
#             cluster_map = self.mapping[cluster]
#             max_rate = cluster_map.vcounts.max() if not cluster_map.vcounts.empty else 0.0
#             if max_rate < thresh:
#                 if cluster_map.vcounts.empty:
#                     low_map_rates.append(pd.Series(0, index=['N/A'], dtype=float))
#                 else:
#                     low_map_rates.append(cluster_map.vcounts)
#                 low_map_rate_clusters.append(cluster)
#
#         if not low_map_rates:
#             return pd.Series(0, index=['N/A'], dtype=float)
#
#         low_map_rates = pd.concat(low_map_rates, axis=0, keys=low_map_rate_clusters)
#         return low_map_rates
#
#     def print_low_map_rates(self, map_thresh: float = 0.75, print_thresh: float = 0.05):
#         """Prints a summary of clusters with low mapping confidence.
#
#         This is a helper method for interactively identifying which clusters
#         will require manual annotation in the `apply` step.
#
#         Parameters
#         ----------
#         map_thresh : float, optional
#             The confidence threshold to identify low-mapping clusters.
#             Defaults to 0.75.
#         print_thresh : float, optional
#             The minimum proportion for an annotation to be printed.
#             Defaults to 0.05.
#         """
#         low_map_rates = self.get_low_map_rates(map_thresh)
#         if low_map_rates.empty:
#             print(f"No clusters found with max mapping rate below {map_thresh}.")
#         else:
#             for cluster in low_map_rates.index.get_level_values(0).unique():
#                 print(f"Cluster {cluster}:")
#                 proportions = low_map_rates.loc[cluster]
#                 print_str = ', '.join([
#                     f"{ct} ({self.leaf_id_map.get(ct, 'N/A')}): {prop:.2f}"
#                     for ct, prop in proportions.items() if prop >= print_thresh
#                 ])
#                 print(print_str)
#                 print()
#
#     def get_top_mapper(self, clusts, map_thresh: float = 0.75):
#         """Gets the top-mapping annotation for clusters below a confidence threshold.
#
#         This is a helper method for getting a mapper to supply to `apply()`, mapping
#         the specific clusters in `clusts` to their top annotation.
#
#         Parameters
#         ----------
#         clusts : List[str]
#             A list of cluster labels to map, a subset of those with low mapping rates
#             based on `map_thresh`.
#         map_thresh : float, optional
#             The confidence threshold to identify low-mapping clusters.
#             Defaults to 0.75.
#         """
#         top_mapper = {}
#         low_map_rates = self.get_low_map_rates(map_thresh)
#         if low_map_rates.empty:
#             print(f"No clusters found with max mapping rate below {map_thresh}.")
#         else:
#             for cluster in low_map_rates.index.get_level_values(0).unique():
#                 if cluster not in clusts:
#                     continue
#                 proportions = low_map_rates.loc[cluster]
#                 top_ct = proportions.idxmax()
#                 top_mapper[cluster] = self.leaf_id_map.get(top_ct, 'N/A')
#         return top_mapper
#
#     def apply(self, threshold: float, cluster_map: Dict[str, Any] = None):
#         """Applies annotations to `adata.obs` based on mapping rates.
#
#         This method performs the final annotation step. For each cluster, if the
#         proportion of its most common annotation is at or above the `threshold`,
#         it is automatically assigned that annotation's full hierarchy. For all
#         clusters falling below the threshold, a manual assignment must be
#         provided in the `cluster_map` dictionary.
#
#         This method modifies `self.adata.obs` in place.
#
#         Parameters
#         ----------
#         threshold : float
#             The minimum proportion for a cluster to be automatically annotated.
#             Must be between 0 and 1.
#         cluster_map : Dict[str, Any], optional
#             A dictionary to manually assign annotations to clusters that fall
#             below the `threshold`. Keys are cluster labels. Values can be:
#             - An integer (a leaf ID from `self.leaf_id_map`).
#             - A list of strings representing the full annotation hierarchy.
#             Defaults to None.
#
#         Raises
#         ------
#         ValueError
#             If any cluster falls below the `threshold` and is not provided in
#             the `cluster_map`.
#         """
#         if cluster_map is None:
#             cluster_map = {}
#
#         unmapped_clusters = []
#         for cluster in self.clusters:
#             max_rate = self.mapping[cluster].vcounts.max() if not self.mapping[cluster].vcounts.empty else 0
#             if max_rate < threshold and cluster not in cluster_map:
#                 unmapped_clusters.append(cluster)
#
#         if unmapped_clusters:
#             raise ValueError(
#                 f"All clusters must be accounted for. The following clusters have a max "
#                 f"mapping rate below the threshold ({threshold}) and are not in the "
#                 f"provided `cluster_map` dictionary: {unmapped_clusters}"
#             )
#
#         id_to_leaf_label = {v: k for k, v in self.leaf_id_map.items()}
#         leaf_nodes = {node.name: node for node in self.hierarchy_root.leaves}
#         new_annots_df = pd.DataFrame(index=self.adata.obs.index, columns=self.annot_vars)
#
#         if self.verbose:
#             print("Applying annotations...")
#         for cluster in self.clusters:
#             cluster_cells = self.obs.index[self.obs[self.cluster_key] == cluster]
#             max_rate = self.mapping[cluster].vcounts.max() if not self.mapping[cluster].vcounts.empty else 0
#             annotation_path = None
#
#             if max_rate >= threshold:
#                 top_annot_label = self.mapping[cluster].vcounts.idxmax()
#                 if top_annot_label in leaf_nodes:
#                     node = leaf_nodes[top_annot_label]
#                     annotation_path = [n.name for n in node.path[1:]]
#             else:
#                 manual_map = cluster_map[cluster]
#                 if isinstance(manual_map, int):
#                     if manual_map not in id_to_leaf_label:
#                         raise ValueError(f"Leaf ID {manual_map} for cluster '{cluster}' not found.")
#                     leaf_label = id_to_leaf_label[manual_map]
#                     if leaf_label not in leaf_nodes:
#                         raise ValueError(f"Leaf label '{leaf_label}' for cluster '{cluster}' not found in hierarchy.")
#                     node = leaf_nodes[leaf_label]
#                     annotation_path = [n.name for n in node.path[1:]]
#                 elif is_listlike(manual_map):
#                     if len(manual_map) != len(self.annot_vars):
#                         raise ValueError(f"Provided path for cluster '{cluster}' has length {len(manual_map)}, expected {len(self.annot_vars)}.")
#                     annotation_path = manual_map
#                 else:
#                     raise TypeError(f"Unsupported map type for cluster '{cluster}': {type(manual_map)}.")
#
#             if annotation_path:
#                 padded_path = annotation_path + [pd.NA] * (len(self.annot_vars) - len(annotation_path))
#                 new_annots_df.loc[cluster_cells, self.annot_vars] = padded_path
#
#         for col in self.annot_vars:
#             self.adata.obs[col] = new_annots_df[col]
#             self.adata.obs[col] = self.adata.obs[col].astype('category')
#
#         if self.verbose:
#             print("Annotations successfully applied to `adata.obs`.")
#
#     def show_tree(self):
#         """Prints a visual representation of the detected annotation hierarchy.
#
#         Leaf nodes with assigned IDs will be marked.
#         """
#         if not self.hierarchy_root:
#             print("Hierarchy tree has not been built.")
#             return
#
#         print("--- Detected Annotation Hierarchy ---")
#         for pre, _, node in RenderTree(self.hierarchy_root):
#             if hasattr(node, 'uid') and node.uid is not None:
#                 print(f"{pre}{node.name} (ID: {node.uid})")
#             else:
#                 print(f"{pre}{node.name}")
#         print("-----------------------------------")
#
#     @staticmethod
#     def annotation(adata: sc.AnnData, 
#                    path_to_annots: str, 
#                    key: str = 'leiden', 
#                    overwrite: bool = False, 
#                    export: bool = False, 
#                    check_genes=False):
#         """
#         Annotate clusters or export annotations using a TSV file.
#
#         This function can either import cell type definitions from a file into `adata.uns`
#         and apply them, or export an existing annotation set from `adata.uns` to a file.
#
#         Parameters
#         ----------
#         adata : sc.AnnData
#             The AnnData object to modify.
#         path_to_annots : str
#             Path to the TSV annotation file.
#         key : str
#             The key in `adata.obs` (e.g., 'leiden') and `adata.uns['annot']` to use.
#         overwrite : bool
#             If True, allows overwriting existing files or `adata.uns` entries.
#         export : bool
#             If True, exports annotations; if False (default), imports them.
#         check_genes : bool
#             If True, checks if all marker genes are present in `adata.var_names`.
#         """
#         if export:
#             # --- Export Logic ---
#             if key not in adata.uns.get('annot', {}):
#                 raise ValueError(f"Key '{key}' not in `adata.uns['annot']`. Cannot export.")
#             if os.path.exists(path_to_annots) and not overwrite:
#                 raise ValueError(f"File '{path_to_annots}' exists. Use `overwrite=True`.")
#
#             annotations = adata.uns['annot'][key]
#             mappers = annotations.get('mappers', {})
#
#             # Use the index from the first mapper as the base
#             if not mappers:
#                  raise ValueError("No mappers found in annotations to export.")
#             base_index = next(iter(mappers.values())).keys()
#
#             df_export = pd.DataFrame(index=pd.Index(base_index, name=key))
#
#             for ct_col, mapper_dict in mappers.items():
#                 df_export[ct_col] = df_export.index.map(mapper_dict)
#
#             # Helper to join lists into strings for TSV
#             def joiner(x):
#                 return ', '.join(map(str, x)) if isinstance(x, list) else x
#
#             df_export['Marker Genes'] = df_export.index.map(lambda i: joiner(annotations.get('markers', {}).get(i, '')))
#             df_export['Sources'] = df_export.index.map(lambda i: joiner(annotations.get('sources', {}).get(i, '')))
#             df_export['Details'] = df_export.index.map(annotations.get('details', {}))
#
#             df_export.to_csv(path_to_annots, sep='\t')
#             print(f"Annotations exported to '{path_to_annots}'")
#
#         else:
#             # --- Import Logic ---
#             if 'annot' not in adata.uns:
#                 adata.uns['annot'] = {}
#             if key in adata.uns['annot'] and not overwrite:
#                 raise ValueError(f"Key '{key}' exists in `adata.uns['annot']`. Use `overwrite=True`.")
#
#             df = pd.read_csv(path_to_annots, sep='\t', header=0, index_col=0)
#             df.index = df.index.astype(str)
#
#             # Parse mappers, markers, and other details
#             mappers = {col: df[col].dropna().to_dict() for col in df.columns if col.startswith('ct')}
#             def parser(x):
#                 return [i.strip() for i in x.strip(' ,').split(',')] if isinstance(x, str) else []
#
#             markers = df['Marker Genes'].fillna('').apply(parser).to_dict()
#             sources = df['Sources'].fillna('').apply(parser).to_dict()
#             details = df['Details'].fillna('').to_dict()
#
#             # Validate marker genes
#             if check_genes:
#                 unique_genes = {gene for gene_list in markers.values() for gene in gene_list}
#                 missing_genes = unique_genes - set(adata.var_names)
#                 missing_genes.discard('')  # Remove empty strings if any
#                 if missing_genes:
#                     raise ValueError(f"Genes not in `adata.var_names`: {', '.join(list(missing_genes)[:5])}...")
#
#             # Store in adata.uns
#             adata.uns['annot'][key] = {
#                 'mappers': mappers,
#                 'markers': markers,
#                 'sources': sources,
#                 'details': details,
#             }
#
#             # Apply annotations to adata.obs
#             for ct_col, mapper in mappers.items():
#                 adata.obs[ct_col] = adata.obs[key].astype(str).map(mapper).astype('category')
#             print(f"Annotations for key '{key}' imported and applied.")
