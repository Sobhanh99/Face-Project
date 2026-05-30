import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Tuple, Union, Any, Optional, Sequence
import numpy as np
from sklearn.manifold import MDS
import os


def get_coords_legend(
    embeds_base_dir: Union[str, Path],
    ws_base_dir: Union[str, Path],
    pca_base_dir: Union[str, Path],
    model_name: str,
    t_fold: int,
    v_fold: int,
    method: str,  # "2d" or "MDS"
    groups_all: Dict[str, np.ndarray],   # index arrays into FULL set
    groups_test: Dict[str, np.ndarray],  # index arrays into FULL set (subset of all samples)
    *,
    # Optional: pass precomputed distances for the FULL set (all samples)
    E_D: np.ndarray | None = None,
    E_D_R: np.ndarray | None = None,
    # Optional filenames
    embeds_filename: str | None = None,
    weights_filename: str | None = None,
    pca_filename_trans: str | None = None,
    pca_filename_mean: str | None = None,
    # MDS params
    random_state: int = 0,
    n_init: int = 4,
    max_iter: int = 300,
    # Numeric safety / memory
    distance_dtype: np.dtype = np.float32,
    eps: float = 1e-12,
) -> Dict[str, Tuple[np.ndarray, ...]]:

    # --------------------
    # Validation
    # --------------------
    method = method.strip()
    if method not in {"2d", "MDS"}:
        raise ValueError('method must be either "2d" or "MDS".')

    embeds_base_dir = Path(embeds_base_dir)
    ws_base_dir = Path(ws_base_dir)
    pca_base_dir = Path(pca_base_dir)

    # --------------------
    # Filenames
    # --------------------
    if embeds_filename is None:
        embeds_filename = f"{model_name}.npy"
    if weights_filename is None:
        weights_filename = f"{model_name}_W_fold_test{t_fold}_val{v_fold}.npy"
    if pca_filename_trans is None:
        pca_filename_trans = f"{model_name}f{t_fold}_f{v_fold}_PCA_trans.npy"
    if pca_filename_mean is None:
        pca_filename_mean = f"{model_name}f{t_fold}_f{v_fold}_PCA_mean.npy"


    # --------------------
    # Load data
    # --------------------
    embeds = np.load(os.path.join(embeds_base_dir, embeds_filename))
    W = np.load(os.path.join(ws_base_dir, weights_filename))
    pca_trans = np.load(os.path.join(pca_base_dir, pca_filename_trans))
    pca_mean = np.load(os.path.join(pca_base_dir, pca_filename_mean))

    n = embeds.shape[0]

    # --------------------
    # L2 normalize rows (TF-style)
    # --------------------
    norms = np.sqrt(np.sum(embeds * embeds, axis=1, keepdims=True))
    norms = np.maximum(norms, eps)
    embeds = embeds / norms

    # --------------------
    # Transform Face spaces
    # --------------------
    fs_org = (embeds - pca_mean) @ pca_trans.T
    fs_new = fs_org @ W

    # --------------------
    # Helpers
    # --------------------
    def _to_idx(idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        if idx.ndim != 1:
            raise ValueError("Group indices must be 1D arrays")
        if np.any(idx < 0) or np.any(idx >= n):
            raise ValueError("Index out of bounds in group indices")
        return idx

    def top2_std_dims(X: np.ndarray) -> np.ndarray:
        stds = np.std(X, axis=0)
        order = np.argsort(stds)
        i1, i2 = order[-1], order[-2]
        return np.column_stack([X[:, i1], X[:, i2]])

    def euclidean_dissimilarity_matrix(X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=distance_dtype, order="C")
        s = np.sum(X * X, axis=1, keepdims=True)
        D2 = s + s.T - 2.0 * (X @ X.T)
        D2 = np.maximum(D2, 0.0)
        return np.sqrt(D2, dtype=np.float64).astype(distance_dtype, copy=False)

    def _validate_groups(groups: Dict[str, np.ndarray], name: str) -> None:
        required = [
            "female", "male",
            "white", "black", "asian",
            "age30", "age45", "age60", "age60plus",
        ]
        missing = [k for k in required if k not in groups]
        if missing:
            raise KeyError(f"{name} is missing required keys: {missing}")

        # touch indices to validate bounds + 1D
        for k in required:
            _to_idx(groups[k])

    def _build_groups_ordered(groups: Dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
        age20_30 = _to_idx(groups["age30"])
        age30_45 = _to_idx(groups["age45"])
        age45_60 = _to_idx(groups["age60"])
        age60_plus = _to_idx(groups["age60plus"])

        return [
            ("female", _to_idx(groups["female"])),
            ("male", _to_idx(groups["male"])),
            ("white", _to_idx(groups["white"])),
            ("black", _to_idx(groups["black"])),
            ("asian", _to_idx(groups["asian"])),
            ("age20_30", age20_30),
            ("age30_45", age30_45),
            ("age45_60", age45_60),
            ("age60_plus", age60_plus),
        ]

    def pick(coords: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return coords[idx, :] 

    def _pack(coords_new: np.ndarray, coords_r: np.ndarray, groups: Dict[str, np.ndarray]) -> Tuple[np.ndarray, ...]:
        groups_ordered = _build_groups_ordered(groups)
        out: list[np.ndarray] = []
        # NEW / transformed space
        for _, idx in groups_ordered:
            out.append(pick(coords_new, idx))
        # ORIGINAL / R space 
        for _, idx in groups_ordered:
            out.append(pick(coords_r, idx))
        return tuple(out)

    # --------------------
    # Validate both group dicts
    # --------------------
    _validate_groups(groups_all, "groups_all")
    _validate_groups(groups_test, "groups_test")

    # --------------------
    # Coordinates (fit ONCE on FULL set)
    # --------------------
    if method == "2d":
        coords_new_all = top2_std_dims(fs_new)
        coords_r_all = top2_std_dims(embeds)
    else:
        if E_D is None:
            E_D = euclidean_dissimilarity_matrix(fs_new)
        if E_D_R is None:
            E_D_R = euclidean_dissimilarity_matrix(embeds)

        coords_new_all = MDS(
            n_components=2,
            dissimilarity="precomputed",
            normalized_stress="auto",
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
        ).fit_transform(E_D)

        coords_r_all = MDS(
            n_components=2,
            dissimilarity="precomputed",
            normalized_stress="auto",
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
        ).fit_transform(E_D_R)

    # --------------------
    # Output: same format as before, but for both splits
    # --------------------
    return {
        "all": _pack(coords_new_all, coords_r_all, groups_all),
        "test": _pack(coords_new_all, coords_r_all, groups_test),
    }


# ----------------------------
# Panel definitions
# ----------------------------
PANEL_DEFS = {
    "Gender": [0, 1],
    "Race":   [2, 3, 4],
    "Age":    [5, 6, 7, 8],
}

PANEL_COLORS = {
    "Gender": ["blue", "red"],
    "Race":   ["blue", "red", "green"],
    "Age":    ["blue", "red", "green", "purple"],
}

PANEL_LABELS = {
    "Gender": ["Female", "Male"],
    "Race":   ["White", "Black", "Asian"],
    "Age":    ["20–30", "30–45", "45–60", "60+"],
}


def _as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.size == 0:
        return a.reshape(0, 2)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"Each coords array must have shape (k,2). Got {a.shape}.")
    return a


def _plot_panel(
    ax: plt.Axes,
    coords9: Sequence[np.ndarray],
    panel: str,
    scatter_size: float,
) -> None:
    idxs = PANEL_DEFS[panel]
    colors = PANEL_COLORS[panel]
    labels = PANEL_LABELS[panel]

    for i, gidx in enumerate(idxs):
        pts = _as_2d(coords9[gidx])
        if pts.shape[0] == 0:
            ax.scatter([], [], s=scatter_size, c=colors[i], label=labels[i])
        else:
            ax.scatter(pts[:, 0], pts[:, 1], s=scatter_size, c=colors[i], label=labels[i])

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_alpha(1e-6)


def plot_coords_grid(
    coords_list: Sequence[Sequence[np.ndarray]],
    model_names: Optional[Sequence[str]] = None,
    *,
    figsize: Tuple[float, float] = (20, 27),
    scatter_size: float = 7,
    title_fontsize: float = 19,
    model_name_fontsize: float = 16,
    legend_fontsize: float = 18,
    legend_markerscale: float = 9.0,
    # spacing controls
    left_margin: float = 0.07,     # reserve space for model names
    bottom_margin: float = 0.10,   # reserve space for legends
    hspace: float = 0.40,
    wspace: float = 0.25,
    # output controls
    show: bool = True,
    save_pdf_path: Union[str, Path, None] = None,
    use_cairo: bool = True,
    dpi: int = 300,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    coords_list: list of models; each model is 18 arrays (k,2):
      0..8   -> NEW space groups
      9..17  -> ORIGINAL/R space groups
    """

    n_models = len(coords_list)
    if n_models == 0:
        raise ValueError("coords_list is empty.")
    if any(len(x) != 18 for x in coords_list):
        bad = [i for i, x in enumerate(coords_list) if len(x) != 18]
        raise ValueError(f"These rows do not have 18 arrays: {bad}")

    if model_names is None:
        model_names = [f"Model {i+1}" for i in range(n_models)]
    if len(model_names) != n_models:
        raise ValueError("model_names length must match coords_list length.")

    # Use cairo backend when saving (must be set BEFORE creating the figure)
    if save_pdf_path is not None and use_cairo:
        try:
            matplotlib.use("cairo")
        except Exception:
            pass

    fig, axs = plt.subplots(n_models, 6, figsize=figsize)
    if n_models == 1:
        axs = np.expand_dims(axs, axis=0)

    col_titles = ["Gender", "Race", "Age", "Gender", "Race", "Age"]

    for r in range(n_models):
        coords18 = coords_list[r]
        coords_new_9 = coords18[0:9]
        coords_r_9   = coords18[9:18]

        # ORIGINAL/R in cols 0..2
        for c, panel in enumerate(["Gender", "Race", "Age"]):
            _plot_panel(axs[r, c], coords_r_9, panel, scatter_size)

        # NEW in cols 3..5
        for c, panel in enumerate(["Gender", "Race", "Age"], start=3):
            _plot_panel(axs[r, c], coords_new_9, panel, scatter_size)

    # Column titles (top row)
    for j in range(6):
        axs[0, j].set_title(col_titles[j], fontsize=title_fontsize)

    # Make room BEFORE adding legends/text; avoid tight_layout clipping
    fig.subplots_adjust(
        left=left_margin,
        bottom=bottom_margin,
        top=0.98,
        right=0.99,
        hspace=hspace,
        wspace=wspace,
    )

    # Model names along the left, aligned to each row
    # Use axes positions to align precisely (robust even if spacing changes)
    for r in range(n_models):
        pos = axs[r, 0].get_position()  # in figure coordinates
        y_center = (pos.y0 + pos.y1) / 2
        fig.text(
            0.015, y_center, str(model_names[r]),
            va="center", ha="left",
            rotation="vertical",
            fontsize=model_name_fontsize,
        )

    # Legends: one per column, placed below the last row
    last_row = n_models - 1
    for j in range(6):
        handles, labels = axs[last_row, j].get_legend_handles_labels()
        axs[last_row, j].legend(
            handles, labels,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),  # below axis
            ncol=1,
            fontsize=legend_fontsize,
            frameon=False,
            markerscale=legend_markerscale,
            handletextpad=0.4,
            borderaxespad=0.0,
        )

    if save_pdf_path is not None:
        save_pdf_path = Path(save_pdf_path)
        save_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_pdf_path), bbox_inches="tight", dpi=dpi)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axs