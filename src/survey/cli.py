# Built-ins
import argparse
import logging
import sys
from pathlib import Path
from typing import NoReturn

# Standard libs
import matplotlib as mpl

# Survey libs
from survey.spatial import segment as spatial_segment
from survey.singlecell import annotate as sc_annotate

def segment_command(args: argparse.Namespace) -> None:
    """
    Executes the segmentation sub-command logic.

    This function is called when the 'segment' command is used. It sets up the
    Matplotlib backend, parses arguments, and calls the main segmentation
    workflow from `survey.spatial.segment`.

    Parameters
    ----------
    args : argparse.Namespace
        An object containing the parsed command-line arguments.
    """

    if args.backend:
        try:
            mpl.use(args.backend)
            logging.info(f"Using Matplotlib backend: {args.backend}")
        except ImportError:
            logging.error(f"Failed to set backend '{args.backend}'. Is it installed?")
            sys.exit(1)
    
    # Parse the comma-separated string of chipnums into a list.
    # The core function now receives a clean list, not a raw string.
    parsed_chipnums = list(map(int, args.chipnums.strip().split(','))) if args.chipnums else None

    try:
        spatial_segment.run_segmentation(
            file_name=args.file_name,
            chipnums=parsed_chipnums,
            color=args.color,
            size=args.size,
            group=args.group,
            delete=args.delete,
            imgdir=args.imgdir
        )
    except (ValueError, FileNotFoundError) as e:
        # Catch expected errors and log them cleanly for the user
        logging.error(e)
        sys.exit(1)


def annotate_command(args: argparse.Namespace) -> None:
    """
    Executes the annotate sub-command: sends exported AnnotPrep artifacts to
    Gemini and writes the returned annotations/citations as CSVs, with a log
    of the whole run stored alongside them.
    """
    artifact_dir = Path(args.artifact_dir).resolve()
    outdir = Path(args.outdir).resolve() if args.outdir else artifact_dir
    log_file = Path(args.log_file).resolve() if args.log_file else sc_annotate.default_log_file(outdir)

    # Replace the generic basicConfig handler with console + file handlers.
    sc_annotate.setup_logging(args.verbose, log_file)
    log = logging.getLogger('survey.annotate')
    log.info('Command: %s', ' '.join(['survey', *sys.argv[1:]]))
    log.info('Log: %s', log_file)

    try:
        sc_annotate.run_annotation(
            artifact_dir=artifact_dir,
            tissue_type=args.tissue_type,
            outdir=outdir,
            model=args.model,
            thinking_level=None if args.thinking_level == 'none' else args.thinking_level,
            synthesis_thinking_level=(None if args.synthesis_thinking_level == 'none'
                                      else args.synthesis_thinking_level),
            batch_mode=args.batch_mode,
            batch_size=args.batch_size,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, EnvironmentError) as e:
        log.error('%s', e)
        sys.exit(1)
    except Exception:
        # Already logged with traceback inside run_annotation.
        sys.exit(1)
    finally:
        log.info('Run finished; log written to %s', log_file)
        logging.shutdown()


def main() -> NoReturn:
    """
    The main entry point for the command-line interface.

    This function sets up logging, defines the argument parser and its
    sub-commands, parses the command-line arguments, and dispatches to the
    appropriate sub-command function.
    """
    # --- Configure logging for the command-line interface ---
    # This setup directs log messages from the library to the console.
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    parser = argparse.ArgumentParser(
        description='A suite of survey tools.',
        formatter_class=argparse.RawTextHelpFormatter
    )
    subparsers = parser.add_subparsers(dest='command', required=True)

    # --- Sub-parser for the 'segment' command ---
    segment_parser = subparsers.add_parser('segment', help='Segment spatial chips interactively.', 
                                           formatter_class=argparse.RawDescriptionHelpFormatter)

    segment_parser.description = \
        """
        Launches an interactive segmentation tool for spatial chips. The tool allows users to
        manually segment chips based on their orthogonal imaging and save the results for
        downstream analysis. The segmentation results can be used for various analyses, including
        spatial pattern recognition and cell type identification. This tool requires that a 
        svp.core.TissueImage object be present in imgs attribute of the svp.core.Chip(s).
        """

    ## --- Positional Arguments ---
    segment_parser.add_argument("file_name", type=str,
                                help="Path to an h5mu file with an `xyz` modality.")
    
    segment_parser.add_argument("imgdir", type=str,
                            help="Directory containing image files.")
    
    ## --- Optional Arguments ---
    segment_parser.add_argument("--chipnums", default=None, type=str,
                                help="Comma-separated chip numbers to process (e.g., '1,2,5'). "
                                     "If not provided, all chipnums will be processed.")
    
    segment_parser.add_argument("--color", default="leiden", type=str,
                                help="The column in `mdata.obs` to use to color the cells (default: 'leiden').")

    segment_parser.add_argument("--size", default=10, type=float,
                                help="Size of the plotted cells (default: 10).")

    segment_parser.add_argument("--group", default="tissue", type=str,
                                help="The column name for storing segmentation results (default: 'tissue').")

    segment_parser.add_argument("--delete", action="store_true",
                                help="If provided, delete any existing segmentation data in the --group column before starting.")

    segment_parser.add_argument("--backend", default=None, type=str,
                                help="Name of the Matplotlib backend to use (e.g., 'TkAgg', 'Qt5Agg')."
                                )
    
    segment_parser.set_defaults(func=segment_command)

    # --- Sub-parser for the 'annotate' command ---
    annotate_parser = subparsers.add_parser(
        'annotate',
        help='Annotate clusters with Gemini (Deep Research-style, with web grounding).',
        formatter_class=argparse.RawTextHelpFormatter,
        description=(
            'Uploads the artifacts exported by `svc.annot.AnnotPrep.export_artifacts()`\n'
            f'({", ".join(sc_annotate.ARTIFACT_FILES)})\n'
            'to Gemini, asks it to annotate each cluster at coarse/medium/fine granularity\n'
            'with literature citations, and writes `annots.csv`, `citations.csv`,\n'
            '`response.json` (the full structured reply), `thoughts.md` (the model\'s\n'
            'streamed reasoning summaries) and `run_info.json` (model, options, prompt).\n'
            'A timestamped log of the run (prompt, model, uploads, thinking, summary,\n'
            'sources) is written next to them. Load the results in Python with\n'
            '`AnnoState.from_annot(outdir)` (survey.singlecell.annotate) and attach them\n'
            'to an AnnData with `.apply(adata)`.\n'
            'Requires the GEMINI_API_KEY environment variable.'
        ),
    )
    annotate_parser.add_argument('artifact_dir', type=str,
                                 help='Directory containing the exported artifact files.')
    annotate_parser.add_argument('tissue_type', type=str, help=sc_annotate.tissue_help_text())
    annotate_parser.add_argument('--outdir', default=None, type=str,
                                 help='Where to write annots.csv / citations.csv / response.json and the\n'
                                      'run log (default: artifact_dir).')
    annotate_parser.add_argument('--model', default=sc_annotate.DEFAULT_MODEL, type=str, metavar='NAME',
                                 help='Gemini model name, e.g. gemini-4-carbon, gemini-2.5-pro, or any newer\n'
                                      f'model ID accepted by the API (default: {sc_annotate.DEFAULT_MODEL}).')
    annotate_parser.add_argument('--thinking-level', default=sc_annotate.DEFAULT_THINKING_LEVEL,
                                 choices=[*sc_annotate.THINKING_LEVELS, 'none'],
                                 help='Reasoning depth for the annotation call(s). Thought summaries are streamed\n'
                                      'to the console/log as the model works and saved to thoughts.md. "none"\n'
                                      'sends no thinking config (model default, no summaries).\n'
                                      'NOTE: thinking tokens count against the ~64K per-call OUTPUT limit, and\n'
                                      'thinking volume scales with the number of clusters. Prefer batching\n'
                                      '(see --batch-mode) over lowering this for large datasets.\n'
                                      f'Default: {sc_annotate.DEFAULT_THINKING_LEVEL}.')
    annotate_parser.add_argument('--batch-mode', default=sc_annotate.DEFAULT_BATCH_MODE,
                                 choices=sc_annotate.BATCH_MODES,
                                 help='auto:   one call for all clusters; if the model runs out of output tokens\n'
                                      '        (MAX_TOKENS), automatically re-run in batches.\n'
                                      'never:  single call only; fail on MAX_TOKENS.\n'
                                      'always: batched from the start (recommended for large datasets).\n'
                                      'Batched mode makes one call per group of clusters (grouped by top-level\n'
                                      'clade of the hierarchy, all data still attached for context), then one\n'
                                      'synthesis call to harmonize labels and write the overall summary.\n'
                                      'Per-batch thoughts/responses are saved under <outdir>/batches/.\n'
                                      f'Default: {sc_annotate.DEFAULT_BATCH_MODE}.')
    annotate_parser.add_argument('--batch-size', default=sc_annotate.DEFAULT_BATCH_SIZE, type=int, metavar='N',
                                 help=f'Maximum clusters per batch (default: {sc_annotate.DEFAULT_BATCH_SIZE}).')
    annotate_parser.add_argument('--synthesis-thinking-level',
                                 default=sc_annotate.DEFAULT_SYNTHESIS_THINKING_LEVEL,
                                 choices=[*sc_annotate.THINKING_LEVELS, 'none'],
                                 help='Reasoning depth for the synthesis call in batched mode. This step is\n'
                                      'mostly editorial (harmonizing labels across batches) and its OUTPUT grows\n'
                                      'with cluster count, so a lower level than --thinking-level is sensible.\n'
                                      '"none" skips synthesis and concatenates batch results as-is.\n'
                                      f'Default: {sc_annotate.DEFAULT_SYNTHESIS_THINKING_LEVEL}.')
    annotate_parser.add_argument('--log-file', default=None, type=str, metavar='PATH',
                                 help='Path for the run log (default: <outdir>/annotate_<timestamp>.log).')
    annotate_parser.add_argument('-v', '--verbose', action='count', default=0,
                                 help='-v for debug console output (the log file always gets debug-level\n'
                                      'detail, including the full prompt).')
    annotate_parser.add_argument('--dry-run', action='store_true',
                                 help='Log the filled-in prompt and file list without calling the API.')
    annotate_parser.set_defaults(func=annotate_command)
    
    args = parser.parse_args()
    args.func(args)

if __name__ == '__main__':
    main()