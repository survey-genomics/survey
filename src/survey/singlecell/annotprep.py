# Built-ins
import io
import pickle
import contextlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import (
    Union, List, Optional, Dict, Tuple, Any, Sequence
)

# Standard libs
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm

# Single-cell libs
import scanpy as sc
import mudata as md

# Other 3rd party libs
from anytree import RenderTree
from anytree.importer import DictImporter

# Survey libs
from survey.genplot import subplots
from survey.genutils import is_listlike, make_logspace
from survey.singlecell.celltype import Clustering, rank_genes, spec_expr
from survey.singlecell.obs import get_obs_df


# ---------------------------------------------------------------------------
# Multiprocessing worker machinery
# ---------------------------------------------------------------------------
# A module-level slot that each worker process populates once (via the
# executor's `initializer`). With the 'fork' start method the AnnData is
# inherited copy-on-write for free; with 'spawn' it is pickled once per worker.
_WORKER_ADATA: Optional[sc.AnnData] = None


def _init_worker(adata: sc.AnnData) -> None:
    global _WORKER_ADATA
    _WORKER_ADATA = adata


def _run_task(task: Dict[str, Any], adata: Optional[sc.AnnData] = None) -> Tuple[int, pd.DataFrame]:
    """
    Execute a single DE task. Returns (run_id, long-format results DataFrame)
    with columns ['rank', 'gene', 'score', 'logfoldchange', 'pval_adj'].
    """
    if adata is None:
        adata = _WORKER_ADATA
    if adata is None:
        raise RuntimeError('Worker AnnData not initialized.')

    key = task['key']
    n_store = task['n_store']

    with contextlib.redirect_stdout(io.StringIO()):
        if task['tool'] == 'rank_genes':
            groups = list(task['groups'])
            if len(groups) == 1:
                ref = 'rest'
            else:
                # Explicit complement so the clade is ranked as ONE combined group
                # (with r='rest', rank_genes ranks each member separately).
                ref = [c for c in adata.obs[key].cat.categories if c not in groups]
            dge = rank_genes(adata, g=groups, r=ref, gb=key, method=task['method'],
                             n_genes=n_store, verbosity=0)
            dge = dge.head(n_store)
            out = pd.DataFrame({
                'gene': dge['names'].values,
                'score': dge['scores'].values.astype(float),
                'logfoldchange': dge['logfoldchanges'].values.astype(float) if 'logfoldchanges' in dge else np.nan,
                'pval_adj': dge['pvals_adj'].values.astype(float) if 'pvals_adj' in dge else np.nan,
            })
        elif task['tool'] == 'spec_expr':
            ser = spec_expr(adata, groups=[list(task['groups']), ['rest']], p=task['p'],
                            key=key, layer=task['layer'], ratio=task['ratio'])
            ser = ser.head(n_store)
            out = pd.DataFrame({
                'gene': ser.index.values,
                'score': ser.values.astype(float),
                'logfoldchange': np.nan,
                'pval_adj': np.nan,
            })
        else:
            raise ValueError(f"Unknown tool: {task['tool']}")

    out.insert(0, 'rank', np.arange(1, len(out) + 1))
    return task['run_id'], out


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class AnnotPrep:
    """
    Prepare marker-gene artifacts for (AI-assisted) cell type annotation.

    Orchestrates the differential-expression (DE) calls needed to build a
    compact marker gene list from a hierarchical Leiden clustering, then
    builds the cluster x gene mean-expression matrix and discretizes it into
    none/low/medium/high levels.

    Intended to be used serially:

    1. ``run_de()``             -> populates ``.runs`` and ``.results`` (parallelized)
    2. ``plot_scores()``        -> inspect score/ratio distributions (human supervision)
    3. ``apply_thresholds()``   -> populates ``.selected`` and ``.gene_list``
    4. ``compute_mean_expr()``  -> populates ``.mean_expr``
    5. ``plot_mean_expr()``     -> inspect mean expression distribution (human supervision)
    6. ``apply_expr_levels()``  -> populates ``.expr_levels``
    7. ``export_artifacts()``   -> write CSV/TXT artifacts for the annotation model

    Parameters
    ----------
    data : sc.AnnData or md.MuData
        The single-cell data. If MuData, `mod` selects the modality.
    tree : dict or Clustering, optional
        The clustering hierarchy. If None, read from ``adata.uns['clustering']``
        (as stored by ``Clustering.store_tree()``). A ``Clustering`` instance is
        also accepted.
    key : str, optional
        Column in ``.obs`` holding the (final/leaf) cluster labels.
    layer : str, optional
        Expression layer used by ``spec_expr`` and the mean-expression matrix.
    mod : str, optional
        Modality to use when `data` is MuData. Defaults to 'rna'.

    Attributes
    ----------
    adata : sc.AnnData
        The (full) AnnData being analyzed.
    root : anytree.Node
        Root of the clustering hierarchy.
    clades : dict
        Maps top-level clade name -> list of leaf cluster labels.
    leaves : list
        All leaf cluster labels (should equal the categories of ``obs[key]``).
    sizes : pd.Series
        Cell counts per leaf cluster.
    runs : pd.DataFrame
        One row per DE call (index = ``run_id``): tool, level, name, groups,
        reference, n_cells, and tool parameters.
    results : pd.DataFrame
        Long-format DE results: run_id, tool, level, name, rank, gene, score, ...
    selected : pd.DataFrame
        Subset of ``results`` passing the thresholds from ``apply_thresholds``.
    gene_list : list
        Unique, order-preserved genes from ``selected``.
    mean_expr : pd.DataFrame
        Cluster x gene mean expression matrix.
    expr_levels : pd.DataFrame
        Cluster x gene matrix of discretized levels (str).
    """

    TOOLS = ('rank_genes', 'spec_expr')

    def __init__(self,
                 data: Union[sc.AnnData, md.MuData],
                 tree: Optional[Union[Dict, Clustering]] = None,
                 key: str = 'leiden',
                 layer: Optional[str] = 'npc-l1p',
                 mod: Optional[str] = None) -> None:

        if isinstance(data, md.MuData):
            self.adata = data[mod if mod is not None else 'rna']
        elif isinstance(data, sc.AnnData):
            self.adata = data
        else:
            raise TypeError('`data` must be an AnnData or MuData object.')

        if key not in self.adata.obs:
            raise KeyError(f"'{key}' not found in adata.obs.")
        if self.adata.obs[key].dtype.name != 'category':
            self.adata.obs[key] = self.adata.obs[key].astype(str).astype('category')
        if layer is not None and layer not in self.adata.layers:
            raise KeyError(f"Layer '{layer}' not found in adata.layers.")

        self.key = key
        self.layer = layer

        # --- Hierarchy ---
        if tree is None:
            if 'clustering' not in self.adata.uns:
                raise KeyError("No `tree` given and adata.uns['clustering'] not found.")
            tree = self.adata.uns['clustering']
        if isinstance(tree, Clustering):
            tree = tree.get_tree_as_dict()
        self.tree_dict = tree
        self.root = DictImporter().import_(tree['tree_data'])

        # Leaves are the current cluster labels. Internal nodes are named '.<label>'
        # where <label> was the cluster's label at the time it was split (the
        # same name shown by `Clustering.show_tree`), so clade names keep the dot.
        self.leaves = [str(n.name) for n in self.root.leaves]
        self.clades: Dict[str, List[str]] = {
            str(child.name): [str(n.name) for n in child.leaves]
            for child in self.root.children
        }

        cats = set(self.adata.obs[key].cat.categories.astype(str))
        if set(self.leaves) != cats:
            raise ValueError(
                'Leaves of the clustering tree do not match the categories of '
                f"adata.obs['{key}'] (tree may be stale). "
                f'Tree-only: {sorted(set(self.leaves) - cats)}; obs-only: {sorted(cats - set(self.leaves))}.'
            )

        self.sizes = self.adata.obs[key].value_counts()
        self.sizes.index = self.sizes.index.astype(str)

        # --- Outputs (populated by methods) ---
        self.runs: Optional[pd.DataFrame] = None
        self.results: Optional[pd.DataFrame] = None
        self.thresholds: Optional[Dict[str, Any]] = None
        self.selected: Optional[pd.DataFrame] = None
        self.gene_list: Optional[List[str]] = None
        self.mean_expr: Optional[pd.DataFrame] = None
        self.mean_expr_scaled: bool = False
        self.expr_cutoffs: Optional[Tuple[float, ...]] = None
        self.expr_level_names: Optional[Tuple[str, ...]] = None
        self.expr_levels: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Hierarchy helpers
    # ------------------------------------------------------------------
    def show_tree(self) -> None:
        """Print the clustering hierarchy."""
        print(self.get_hierarchy_text())

    def get_hierarchy_text(self) -> str:
        """Return the rendered clustering hierarchy as a string."""
        lines = [f'{pre}{node.name}' for pre, _, node in RenderTree(self.root)]
        return '\n'.join(lines)

    # ------------------------------------------------------------------
    # Task construction
    # ------------------------------------------------------------------
    @staticmethod
    def _p_range_for_size(n_cells: int, size_bins: Dict[float, Tuple[float, float]]) -> Tuple[float, float]:
        for upper in sorted(size_bins):
            if n_cells <= upper:
                return size_bins[upper]
        return size_bins[max(size_bins)]

    def build_tasks(self,
                    clade_rank: bool = True,
                    leaf_rank: bool = True,
                    leaf_spec: bool = True,
                    rank_method: str = 't',
                    spec_ratio: str = 'percent',
                    p_step: float = 0.05,
                    size_bins: Optional[Dict[float, Tuple[float, float]]] = None,
                    n_store: int = 50) -> pd.DataFrame:
        """
        Build the table of DE calls to perform (does not run them).

        Parameters
        ----------
        clade_rank : bool
            Run ``rank_genes`` on each top-level clade (all its leaves as one
            group) vs rest. Clades consisting of a single leaf are skipped
            (covered by `leaf_rank`).
        leaf_rank : bool
            Run ``rank_genes`` on each leaf cluster vs rest.
        leaf_spec : bool
            Run a ``spec_expr`` sweep over `p` on each leaf cluster vs rest.
        rank_method : {'t', 'l'}
            Method passed to ``rank_genes``.
        spec_ratio : {'percent', 'mean'}
            Ratio type passed to ``spec_expr``.
        p_step : float
            Step of the `p` sweep for ``spec_expr``.
        size_bins : dict, optional
            Maps an upper cluster-size bound (cells, inclusive) to the
            ``(p_min, p_max)`` sweep range used for clusters up to that size.
            The largest key catches everything above. Default:
            ``{1000: (0.2, 0.5), np.inf: (0.05, 0.2)}``.
        n_store : int
            Number of top genes to store per call (for threshold exploration).
            The per-call contribution limit is applied later in
            ``apply_thresholds``.

        Returns
        -------
        pd.DataFrame
            The `runs` table (also stored in ``self.runs``).
        """
        if size_bins is None:
            size_bins = {1000: (0.2, 0.5), np.inf: (0.05, 0.2)}

        rows = []

        def add(tool, level, name, groups, **params):
            rows.append({
                'tool': tool,
                'level': level,
                'name': name,
                'groups': list(groups),
                'reference': 'rest',
                'n_cells': int(self.sizes.loc[list(groups)].sum()),
                **params,
            })

        if clade_rank:
            for clade, members in self.clades.items():
                if len(members) > 1:
                    add('rank_genes', 'clade', clade, members, method=rank_method, p=np.nan, ratio=None)
        if leaf_rank:
            for leaf in self.leaves:
                add('rank_genes', 'leaf', leaf, [leaf], method=rank_method, p=np.nan, ratio=None)
        if leaf_spec:
            for leaf in self.leaves:
                p_min, p_max = self._p_range_for_size(int(self.sizes.loc[leaf]), size_bins)
                for p in np.round(np.arange(p_min, p_max + p_step / 2, p_step), 4):
                    add('spec_expr', 'leaf', leaf, [leaf], method=None, p=float(p), ratio=spec_ratio)

        runs = pd.DataFrame(rows)
        runs.index.name = 'run_id'
        runs['n_store'] = n_store
        self.runs = runs
        return runs

    # ------------------------------------------------------------------
    # DE execution
    # ------------------------------------------------------------------
    def _make_slim_adata(self) -> sc.AnnData:
        """Build a minimal AnnData (X, DE layer, cluster key) to hand to workers."""
        layers = {}
        if self.layer is not None:
            X_layer = self.adata.layers[self.layer]
            # spec_expr converts to CSR on every call otherwise
            layers[self.layer] = X_layer if isinstance(X_layer, csr_matrix) else csr_matrix(X_layer)
        slim = sc.AnnData(
            X=self.adata.X,
            obs=self.adata.obs[[self.key]].copy(),
            var=pd.DataFrame(index=self.adata.var_names),
            layers=layers,
        )
        slim.obs[self.key] = slim.obs[self.key].astype(str).astype('category')
        if self.adata.raw is not None:
            # scanpy's rank_genes_groups defaults to .raw when present; keep parity.
            slim.raw = self.adata.raw.to_adata()
        return slim

    def _precompute_p_expr(self, slim: sc.AnnData) -> None:
        """Populate the P_expr cache once so workers don't each recompute it."""
        if self.runs is None or not (self.runs['tool'] == 'spec_expr').any():
            return
        first = self.runs.loc[self.runs['tool'] == 'spec_expr'].iloc[0]
        with contextlib.redirect_stdout(io.StringIO()):
            spec_expr(slim, groups=[list(first['groups']), ['rest']], p=0.99,
                      key=self.key, layer=self.layer, ratio=first['ratio'])

    def run_de(self,
               nproc: int = 4,
               progress: bool = True,
               **build_kwargs) -> pd.DataFrame:
        """
        Run all DE calls (in parallel) and collect results.

        If ``build_tasks`` has not been called, it is called with
        `build_kwargs`. Results are stored in ``self.results`` and returned.

        Parameters
        ----------
        nproc : int
            Number of worker processes. ``1`` runs serially in-process.
        progress : bool
            Show a progress bar.
        **build_kwargs
            Passed to ``build_tasks`` if tasks have not yet been built.

        Returns
        -------
        pd.DataFrame
            Long-format results with columns
            ['run_id', 'tool', 'level', 'name', 'rank', 'gene', 'score',
            'logfoldchange', 'pval_adj'].
        """
        if self.runs is None or build_kwargs:
            self.build_tasks(**build_kwargs)

        slim = self._make_slim_adata()
        self._precompute_p_expr(slim)

        tasks = []
        for run_id, row in self.runs.iterrows():
            tasks.append({
                'run_id': int(run_id),
                'tool': row['tool'],
                'groups': row['groups'],
                'key': self.key,
                'layer': self.layer,
                'method': row['method'],
                'p': row['p'],
                'ratio': row['ratio'],
                'n_store': int(row['n_store']),
            })

        collected: Dict[int, pd.DataFrame] = {}
        pbar = tqdm(total=len(tasks), desc='DE runs', disable=not progress)

        if nproc <= 1:
            for task in tasks:
                run_id, df = _run_task(task, adata=slim)
                collected[run_id] = df
                pbar.update(1)
        else:
            start_method = 'fork' if 'fork' in mp.get_all_start_methods() else None
            ctx = mp.get_context(start_method) if start_method else mp.get_context()
            with ProcessPoolExecutor(max_workers=nproc, mp_context=ctx,
                                     initializer=_init_worker, initargs=(slim,)) as ex:
                futures = [ex.submit(_run_task, task) for task in tasks]
                for fut in as_completed(futures):
                    run_id, df = fut.result()
                    collected[run_id] = df
                    pbar.update(1)
        pbar.close()

        frames = []
        for run_id in self.runs.index:
            df = collected[run_id].copy()
            df.insert(0, 'run_id', run_id)
            frames.append(df)
        results = pd.concat(frames, ignore_index=True)
        results = results.merge(self.runs[['tool', 'level', 'name']], left_on='run_id', right_index=True)
        results = results[['run_id', 'tool', 'level', 'name', 'rank', 'gene', 'score', 'logfoldchange', 'pval_adj']]
        self.results = results
        return results

    # ------------------------------------------------------------------
    # Persistence of the (expensive) intermediate
    # ------------------------------------------------------------------
    def save_de(self, path: Union[str, Path]) -> None:
        """Pickle ``runs`` and ``results`` to `path`."""
        with open(path, 'wb') as f:
            pickle.dump({'runs': self.runs, 'results': self.results}, f)

    def load_de(self, path: Union[str, Path]) -> None:
        """Load ``runs`` and ``results`` previously saved with ``save_de``."""
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.runs, self.results = d['runs'], d['results']

    # ------------------------------------------------------------------
    # Threshold exploration / application
    # ------------------------------------------------------------------
    def _candidates(self, max_genes_per_run: int) -> pd.DataFrame:
        if self.results is None:
            raise RuntimeError('No results; call `run_de()` first.')
        return self.results[self.results['rank'] <= max_genes_per_run]

    @staticmethod
    def _resolve_threshold(thr: Union[float, Dict[str, float], None], level: str) -> float:
        if thr is None:
            return -np.inf
        if isinstance(thr, dict):
            return thr.get(level, -np.inf)
        return float(thr)

    def _select(self,
                rank_score: Union[float, Dict[str, float], None],
                spec_ratio: Union[float, Dict[str, float], None],
                max_genes_per_run: int) -> pd.DataFrame:
        cand = self._candidates(max_genes_per_run)
        thr = np.where(
            cand['tool'] == 'rank_genes',
            cand['level'].map(lambda lv: self._resolve_threshold(rank_score, lv)),
            cand['level'].map(lambda lv: self._resolve_threshold(spec_ratio, lv)),
        )
        return cand[cand['score'].values >= thr]

    def n_unique_genes(self,
                       rank_score: Optional[float] = None,
                       spec_ratio: Optional[float] = None,
                       max_genes_per_run: int = 10) -> int:
        """Number of unique genes that would be selected with these thresholds."""
        return self._select(rank_score, spec_ratio, max_genes_per_run)['gene'].nunique()

    def plot_scores(self,
                    max_genes_per_run: int = 10,
                    rank_score: Optional[float] = None,
                    spec_ratio: Optional[float] = None,
                    bins: int = 60,
                    fss: float = 4,
                    ar: float = 1.4) -> np.ndarray:
        """
        Plot score distributions to guide threshold selection.

        Top row: ``rank_genes`` t-scores (linear). Bottom row: ``spec_expr``
        ratios (log). Left column: histogram of candidate scores (rank <=
        `max_genes_per_run`), colored by level. Right column: number of unique
        genes retained vs threshold for that tool alone.

        Parameters
        ----------
        max_genes_per_run : int
            Per-call contribution cap used to define candidate genes.
        rank_score, spec_ratio : float, optional
            Draw vertical lines at these candidate thresholds.
        bins : int
            Number of histogram bins.
        fss, ar : float
            Figure size scaler and per-axis aspect ratio.

        Returns
        -------
        np.ndarray
            Array of axes (2 x 2).
        """
        cand = self._candidates(max_genes_per_run)
        fig, axes = subplots(4, ncols=2, fss=fss, ar=ar)
        axes = np.asarray(axes).reshape(2, 2)

        specs = [
            ('rank_genes', 'score (t-statistic)', False, rank_score),
            ('spec_expr', 'ratio (expressors / non-expressors)', True, spec_ratio),
        ]
        for (tool, xlabel, log, thr), (ax_hist, ax_cum) in zip(specs, axes):
            sub = cand[cand['tool'] == tool]
            if sub.empty:
                ax_hist.set_title(f'{tool}: no results')
                ax_cum.set_axis_off()
                continue
            vals = sub['score'].values
            vals = vals[np.isfinite(vals)]
            pos = vals[vals > 0]
            if log:
                lo, hi = max(pos.min(), 1e-3), pos.max()
                edges = make_logspace(lo, hi, bins)
            else:
                lo, hi = vals.min(), vals.max()
                edges = np.linspace(lo, hi, bins)

            for level, lsub in sub.groupby('level'):
                ax_hist.hist(lsub['score'].values, bins=edges, alpha=0.6, label=level)
            ax_hist.legend(title='level', fontsize=8)
            ax_hist.set_xlabel(xlabel)
            ax_hist.set_ylabel('# candidate genes (non-unique)')
            ax_hist.set_title(f'{tool}: top {max_genes_per_run} per call')

            grid = edges
            n_unique = [sub.loc[sub['score'] >= t, 'gene'].nunique() for t in grid]
            ax_cum.plot(grid, n_unique)
            ax_cum.set_xlabel(f'{xlabel} threshold')
            ax_cum.set_ylabel('# unique genes retained')
            ax_cum.set_title(f'{tool}: unique genes vs threshold')
            for y in (100, 300):
                ax_cum.axhline(y, color='gray', ls=':', lw=1)

            if log:
                ax_hist.set_xscale('log')
                ax_cum.set_xscale('log')
            if thr is not None:
                for ax in (ax_hist, ax_cum):
                    ax.axvline(thr, color='r', ls='--', lw=1)

        fig.tight_layout()
        return axes

    def apply_thresholds(self,
                         rank_score: Union[float, Dict[str, float], None],
                         spec_ratio: Union[float, Dict[str, float], None],
                         max_genes_per_run: int = 10,
                         verbose: bool = True) -> List[str]:
        """
        Apply score thresholds and the per-call cap to build the gene list.

        Parameters
        ----------
        rank_score : float or dict or None
            Minimum ``rank_genes`` score. A dict may give per-level thresholds,
            e.g. ``{'clade': 20, 'leaf': 15}``. None keeps everything.
        spec_ratio : float or dict or None
            Minimum ``spec_expr`` ratio (same semantics as `rank_score`).
        max_genes_per_run : int
            Maximum genes any single DE call may contribute (before uniquing).
        verbose : bool
            Print a summary.

        Returns
        -------
        list of str
            Unique genes, order preserved (clade rank -> leaf rank -> spec sweep,
            each by run order then rank). Also stored in ``self.gene_list``;
            the passing rows are in ``self.selected``.
        """
        sel = self._select(rank_score, spec_ratio, max_genes_per_run)
        sel = sel.sort_values(['run_id', 'rank'])
        self.selected = sel
        self.gene_list = list(dict.fromkeys(sel['gene'].tolist()))
        self.thresholds = {'rank_score': rank_score, 'spec_ratio': spec_ratio,
                           'max_genes_per_run': max_genes_per_run}
        if verbose:
            by_tool = sel.groupby('tool')['gene'].nunique()
            print(f'{len(sel)} passing rows -> {len(self.gene_list)} unique genes '
                  f'({", ".join(f"{t}: {n}" for t, n in by_tool.items())}).')
            # Leaves with no contribution are worth knowing about
            covered = set(sel.loc[sel['level'] == 'leaf', 'name'])
            missing = [l for l in self.leaves if l not in covered]
            if missing:
                print(f'Leaf clusters with no passing genes: {missing}')
        return self.gene_list

    # ------------------------------------------------------------------
    # Mean expression matrix and discretization
    # ------------------------------------------------------------------
    def compute_mean_expr(self,
                          genes: Optional[Sequence[str]] = None,
                          layer: Optional[str] = 'use_default',
                          scale: bool = False) -> pd.DataFrame:
        """
        Compute the cluster x gene mean-expression matrix.

        Parameters
        ----------
        genes : sequence of str, optional
            Genes to include. Defaults to ``self.gene_list``.
        layer : str, optional
            Layer to average. Defaults to the instance `layer`.
        scale : bool
            If True, z-score each gene across all cells (mean 0, variance 1)
            before averaging per cluster, so level cutoffs are relative to
            each gene's own dynamic range rather than its absolute expression.

        Returns
        -------
        pd.DataFrame
            Clusters (index) x genes (columns). Also stored in ``self.mean_expr``.
        """
        if genes is None:
            if self.gene_list is None:
                raise RuntimeError('No genes given and `apply_thresholds()` has not been run.')
            genes = self.gene_list
        genes = list(dict.fromkeys(genes))
        if layer == 'use_default':
            layer = self.layer
        df = get_obs_df(self.adata, features=genes, obs_keys=self.key, layer=layer)
        if scale:
            expr = df[genes]
            std = expr.std(ddof=0).replace(0, 1.0)
            df[genes] = (expr - expr.mean()) / std
        mean_expr = df.groupby(self.key, observed=True).mean()
        mean_expr.index = mean_expr.index.astype(str)
        self.mean_expr = mean_expr
        self.mean_expr_scaled = scale
        return mean_expr

    def plot_mean_expr(self,
                       cutoffs: Optional[Sequence[float]] = None,
                       xlim: Tuple[float, float] = (1e-3, 1e1),
                       bins: int = 100,
                       fss: float = 4,
                       ar: float = 3) -> plt.Axes:
        """
        Histogram (log x) of all cluster x gene mean expression values.

        Parameters
        ----------
        cutoffs : sequence of float, optional
            Draw vertical lines at these candidate level cutoffs.
        xlim : tuple
            Range of the log-spaced bins (ignored when ``mean_expr`` was
            computed with ``scale=True``; linear bins are used instead).
        bins : int
            Number of bins.
        fss, ar : float
            Figure size scaler and aspect ratio.
        """
        if self.mean_expr is None:
            raise RuntimeError('Call `compute_mean_expr()` first.')
        fig, ax = subplots(1, ar=ar, fss=fss)
        vals = self.mean_expr.values.flatten()
        if self.mean_expr_scaled:
            # z-scored values span negative to positive; use linear bins
            ax.hist(vals, bins=bins)
            ax.set_xlabel('Mean scaled expression (z-score)')
        else:
            ax.hist(vals, bins=make_logspace(xlim[0], xlim[1], bins))
            ax.set_xscale('log')
            ax.set_xlabel('Mean expression (log scale)')
        ax.set_ylabel('Number of cluster x gene entries')
        if cutoffs is not None:
            for c in cutoffs:
                ax.axvline(c, color='r', ls='--', lw=1)
        return ax

    def apply_expr_levels(self,
                          cutoffs: Sequence[float],
                          names: Sequence[str] = ('none', 'low', 'medium', 'high'),
                          verbose: bool = True) -> pd.DataFrame:
        """
        Discretize ``mean_expr`` into categorical levels.

        Parameters
        ----------
        cutoffs : sequence of float
            Increasing cutoffs; values < cutoffs[0] get names[0], values in
            [cutoffs[i-1], cutoffs[i]) get names[i], values >= cutoffs[-1]
            get names[-1].
        names : sequence of str
            Level names; must be ``len(cutoffs) + 1``.
        verbose : bool
            Print the level counts.

        Returns
        -------
        pd.DataFrame
            Clusters x genes matrix of level names (str). Also stored in
            ``self.expr_levels``.
        """
        if self.mean_expr is None:
            raise RuntimeError('Call `compute_mean_expr()` first.')
        if len(names) != len(cutoffs) + 1:
            raise ValueError('`names` must have exactly one more entry than `cutoffs`.')
        idx = np.digitize(self.mean_expr.values, bins=list(cutoffs), right=False)
        levels = pd.DataFrame(np.asarray(names, dtype=object)[idx],
                              index=self.mean_expr.index, columns=self.mean_expr.columns)
        self.expr_cutoffs = tuple(cutoffs)
        self.expr_level_names = tuple(names)
        self.expr_levels = levels
        if verbose:
            counts = pd.Series(levels.values.flatten()).value_counts().reindex(list(names)).fillna(0).astype(int)
            print(counts.to_string())
        return levels

    # ------------------------------------------------------------------
    # Cluster-level context artifacts
    # ------------------------------------------------------------------
    def get_umap_centroids(self, basis: str = 'umap') -> pd.DataFrame:
        """Per-cluster centroid of ``obsm['X_<basis>']`` (columns 'x', 'y')."""
        df = get_obs_df(self.adata, obsm_keys=f'X_{basis}', obs_keys=self.key)
        cent = df.groupby(self.key, observed=True).mean()
        cent = cent.rename(columns={f'X_{basis}_0': 'x', f'X_{basis}_1': 'y'})
        cent.index = cent.index.astype(str)
        return cent

    def get_cluster_proportions(self) -> pd.Series:
        """Percent of cells in each cluster."""
        vc = self.adata.obs[self.key].value_counts(normalize=True).sort_index() * 100
        vc.index = vc.index.astype(str)
        vc.name = 'percent'
        return vc

    def export_artifacts(self,
                         outdir: Union[str, Path],
                         basis: str = 'umap',
                         prefix: str = '') -> Dict[str, Path]:
        """
        Write artifacts for the annotation model to `outdir`.

        Files: ``mean_expr_levels.csv``, ``mean_expr.csv``, ``gene_list.txt``,
        ``cluster_hierarchy.txt``, ``umap_centroids.csv``,
        ``cluster_proportions.csv``, and (if available) ``de_runs.csv`` /
        ``de_selected.csv``.

        Returns
        -------
        dict
            Mapping of artifact name -> written path.
        """
        if self.expr_levels is None:
            raise RuntimeError('Call `apply_expr_levels()` first.')
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        written = {}

        def p(name):
            return outdir / f'{prefix}{name}'

        self.expr_levels.to_csv(p('mean_expr_levels.csv'), index_label=self.key)
        written['mean_expr_levels'] = p('mean_expr_levels.csv')
        self.mean_expr.to_csv(p('mean_expr.csv'), index_label=self.key, float_format='%.4g')
        written['mean_expr'] = p('mean_expr.csv')
        p('gene_list.txt').write_text('\n'.join(self.expr_levels.columns) + '\n')
        written['gene_list'] = p('gene_list.txt')
        p('cluster_hierarchy.txt').write_text(self.get_hierarchy_text() + '\n')
        written['cluster_hierarchy'] = p('cluster_hierarchy.txt')
        self.get_umap_centroids(basis).to_csv(p('umap_centroids.csv'), index_label=self.key, float_format='%.1f')
        written['umap_centroids'] = p('umap_centroids.csv')
        self.get_cluster_proportions().to_csv(p('cluster_proportions.csv'), index_label=self.key, float_format='%.2f')
        written['cluster_proportions'] = p('cluster_proportions.csv')
        if self.runs is not None:
            runs = self.runs.copy()
            runs['groups'] = runs['groups'].map(lambda g: ','.join(map(str, g)))
            runs.to_csv(p('de_runs.csv'))
            written['de_runs'] = p('de_runs.csv')
        if self.selected is not None:
            self.selected.to_csv(p('de_selected.csv'), index=False, float_format='%.4g')
            written['de_selected'] = p('de_selected.csv')
        return written
